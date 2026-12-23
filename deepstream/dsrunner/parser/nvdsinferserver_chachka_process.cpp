/*
 * nvinferserver custom processor for Chackalica's letterboxed models (RF-DETR,
 * later YOLOX and RTMO): tells the engine, per frame, which part of its square
 * input is picture and which is padding.
 *
 * Why it exists: with `maintain_aspect_ratio: 1` nvinferserver scales each frame
 * to fit the S x S network input and fills the rest with black (0), bottom-right.
 * Our models were trained with a different pad colour (mean grey, or 114 grey),
 * and the engine cannot tell padding from a genuinely black picture on its own.
 * So this fills the engine's second input
 *
 *   valid_hw  [B, 2] float32   rows, columns of real picture in the S x S input
 *
 * and the graph (dsrunner/build.py) repaints everything outside that rectangle
 * with the model's own pad colour, normalizes, runs the model and clips/scales
 * the boxes, all on the GPU. This side only writes two numbers per frame.
 *
 * The rectangle is computed exactly as nvinferserver computes it for the frame
 * it is scaling (libs/nvdsinferserver/infer_preprocess.cpp, DeepStream 9.1):
 * source size rounded down to even, scaled to fit, rounded down to even.
 *
 * As a second stage (PROCESS_MODE_CLIP_OBJECTS: the model on person regions)
 * each batch slot is an object cropped out of the frame, and what is scaled is
 * the crop: its rect_params truncated to whole pixels, as gstnvinferserver_impl
 * crops it. The object list in the options says which slot is which.
 *
 * It also marks every frame it ran on as inferred (NvDsFrameMeta.bInferDone),
 * for the video evals, which take the raw output tensors (postprocess `other`)
 * and parse them in Python. nvinferserver only sets that flag when it parses
 * detections itself, and nvtracker reads it to tell a frame with no detections
 * from a frame the model skipped. Without it NvSORT never starts a track: every
 * DeepStream eval before 2026-12-14 recorded no track ids (all 0). For a model
 * without `valid_hw` (a stretched, square input) it does only this.
 *
 * Wire-up (config_infer.txt):
 *   preprocess { tensor_name: "input_rgb255"  maintain_aspect_ratio: 1  symmetric_padding: 0 ... }
 *   extra { custom_process_funcion: "CreateInferServerCustomProcess" }
 *   custom_lib { path: "./libnvds_chachka.so" }
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "infer_custom_process.h"
#include "nvbufsurface.h"
#include "nvdsmeta.h"

namespace dsis = nvdsinferserver;

namespace {

const char* kValidInput = "valid_hw";

int roundDown2(double v) { return static_cast<int>(v) & ~1; }

// nvinferserver's letterbox content size for a srcW x srcH frame into dstW x dstH.
void contentSize(uint32_t frameW, uint32_t frameH, int dstW, int dstH, int& outW, int& outH) {
    const int srcW = static_cast<int>(frameW) & ~1;
    const int srcH = static_cast<int>(frameH) & ~1;
    int w = dstW, h = dstH;
    if (srcW > 0 && srcH > 0) {
        const double hdest = dstW * srcH / static_cast<double>(srcW);
        const double wdest = dstH * srcW / static_cast<double>(srcH);
        if (hdest <= dstH) {
            h = static_cast<int>(hdest);
        } else {
            w = static_cast<int>(wdest);
        }
    }
    outW = roundDown2(w);
    outH = roundDown2(h);
}

class ChachkaProcess : public dsis::IInferCustomProcessor {
public:
    void supportInputMemType(dsis::InferMemType& type) override { type = dsis::InferMemType::kCpu; }

    bool requireInferLoop() const override { return false; }

    NvDsInferStatus extraInputProcess(const std::vector<dsis::IBatchBuffer*>& primaryInputs,
                                      std::vector<dsis::IBatchBuffer*>& extraInputs,
                                      const dsis::IOptions* options) override {
        if (primaryInputs.empty() || !options) {
            std::fprintf(stderr, "[chachka] extraInputProcess: no primary input or options\n");
            return NVDSINFER_CUSTOM_LIB_FAILED;
        }
        dsis::IBatchBuffer* valid = nullptr;
        for (auto* buf : extraInputs) {
            if (buf && buf->getBufDesc().name == kValidInput) valid = buf;
        }
        if (!valid) {
            return NVDSINFER_SUCCESS;  // a square model: nothing to fill
        }
        const auto& vdesc = valid->getBufDesc();
        if (vdesc.dataType != dsis::InferDataType::kFp32) {
            std::fprintf(stderr, "[chachka] '%s' must be float32\n", kValidInput);
            return NVDSINFER_CUSTOM_LIB_FAILED;
        }

        // Network input H, W: the last two dims of the primary tensor (NCHW).
        const auto& pdesc = primaryInputs[0]->getBufDesc();
        if (pdesc.dims.numDims < 2) {
            std::fprintf(stderr, "[chachka] unexpected primary input rank %u\n", pdesc.dims.numDims);
            return NVDSINFER_CUSTOM_LIB_FAILED;
        }
        const int netH = pdesc.dims.d[pdesc.dims.numDims - 2];
        const int netW = pdesc.dims.d[pdesc.dims.numDims - 1];

        std::vector<NvBufSurfaceParams*> surfaces;
        if (!options->hasValue(OPTION_NVDS_BUF_SURFACE_PARAMS_LIST) ||
            options->getValueArray(OPTION_NVDS_BUF_SURFACE_PARAMS_LIST, surfaces) !=
                NVDSINFER_SUCCESS) {
            std::fprintf(stderr, "[chachka] no surface params in the inference options\n");
            return NVDSINFER_CUSTOM_LIB_FAILED;
        }

        // A second stage's slots are objects: their crops are what gets scaled.
        std::vector<NvDsObjectMeta*> objects;
        if (options->hasValue(OPTION_NVDS_OBJ_META_LIST) &&
            options->getValueArray(OPTION_NVDS_OBJ_META_LIST, objects) != NVDSINFER_SUCCESS) {
            objects.clear();
        }

        // Batched engine (max_batch_size > 0): dims are [2] and each frame has its
        // own slot. Non-batched: dims are [B, 2] in one block.
        const bool perFrameSlots = vdesc.dims.numDims == 1;
        uint32_t batch = primaryInputs[0]->getBatchSize();
        if (batch == 0) batch = pdesc.dims.numDims >= 4 ? pdesc.dims.d[0] : 1;
        if (surfaces.size() < batch) {
            std::fprintf(stderr, "[chachka] %zu surfaces for a batch of %u\n", surfaces.size(), batch);
            return NVDSINFER_CUSTOM_LIB_FAILED;
        }
        for (uint32_t i = 0; i < batch; ++i) {
            int w = netW, h = netH;
            const NvDsObjectMeta* obj = i < objects.size() ? objects[i] : nullptr;
            if (obj) {
                contentSize(static_cast<uint32_t>(obj->rect_params.width),
                            static_cast<uint32_t>(obj->rect_params.height), netW, netH, w, h);
            } else if (surfaces[i]) {
                contentSize(surfaces[i]->width, surfaces[i]->height, netW, netH, w, h);
            }
            float* slot = perFrameSlots ? static_cast<float*>(valid->getBufPtr(i))
                                        : static_cast<float*>(valid->getBufPtr(0)) + 2 * i;
            if (!slot) return NVDSINFER_CUSTOM_LIB_FAILED;
            slot[0] = static_cast<float>(h);
            slot[1] = static_cast<float>(w);
        }
        return NVDSINFER_SUCCESS;
    }

    NvDsInferStatus inferenceDone(const dsis::IBatchArray*, const dsis::IOptions* options) override {
        // Outputs go to the bbox parser / tensor meta as usual. Mark the frames
        // inferred, as nvinferserver does only when it parses detections itself.
        std::vector<NvDsFrameMeta*> frames;
        if (options && options->hasValue(OPTION_NVDS_FRAME_META_LIST) &&
            options->getValueArray(OPTION_NVDS_FRAME_META_LIST, frames) == NVDSINFER_SUCCESS) {
            for (auto* frame : frames) {
                if (frame) frame->bInferDone = TRUE;
            }
        }
        return NVDSINFER_SUCCESS;
    }

    void notifyError(NvDsInferStatus) override {}
};

}  // namespace

extern "C" dsis::IInferCustomProcessor* CreateInferServerCustomProcess(const char*, uint32_t) {
    return new ChachkaProcess();
}
