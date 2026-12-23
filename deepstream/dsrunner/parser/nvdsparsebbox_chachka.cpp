/*
 * Bounding-box parser for the DETR-family detectors Chackalica exports to
 * DeepStream (RT-DETR, D-FINE): nvinferserver calls it for every inferred frame
 * and turns the model's raw output tensors into objects in the frame metadata.
 *
 * It does exactly what dsrunner/evaluate.py's Clip.parse does for video evals,
 * so a bundle reports the boxes our eval numbers were measured on:
 *
 *   boxes  [K, 4]  normalized x1, y1, x2, y2 of the network input (0..1)
 *   scores [K]     confidence
 *   labels [K]     class id (int32 or int64)
 *
 * A box is kept when its score reaches the class's pre-cluster threshold from
 * the nvinferserver config (per_class_params / confidence threshold), after
 * clipping to the image and dropping empty ones. The model already did its own
 * set prediction (no NMS needed), so the config uses no clustering.
 *
 * Output coordinates are in network-input pixels, as DeepStream expects; it
 * maps them back to the frame itself, undoing its own stretch or letterbox
 * scaling. (For letterboxed models the engine has already clipped the boxes to
 * the picture, so none land in the padding.)
 *
 * Build: see Makefile (needs the DeepStream 9.1 headers).
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "nvdsinfer_custom_impl.h"

namespace {

const NvDsInferLayerInfo* findLayer(const std::vector<NvDsInferLayerInfo>& layers,
                                    const char* name) {
    for (const auto& layer : layers) {
        if (layer.layerName && std::strcmp(layer.layerName, name) == 0) return &layer;
    }
    return nullptr;
}

float clip01(float v) { return std::min(1.0f, std::max(0.0f, v)); }

int64_t labelAt(const NvDsInferLayerInfo& layer, unsigned i) {
    switch (layer.dataType) {
        case INT64: return static_cast<const int64_t*>(layer.buffer)[i];
        case INT32: return static_cast<const int32_t*>(layer.buffer)[i];
        case FLOAT: return static_cast<int64_t>(static_cast<const float*>(layer.buffer)[i]);
        default:    return -1;
    }
}

}  // namespace

extern "C" bool NvDsInferParseChachkaDetr(
        std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
        NvDsInferNetworkInfo const& networkInfo,
        NvDsInferParseDetectionParams const& detectionParams,
        std::vector<NvDsInferObjectDetectionInfo>& objectList) {
    const NvDsInferLayerInfo* boxes = findLayer(outputLayersInfo, "boxes");
    const NvDsInferLayerInfo* scores = findLayer(outputLayersInfo, "scores");
    const NvDsInferLayerInfo* labels = findLayer(outputLayersInfo, "labels");
    if (!boxes || !scores || !labels) return false;
    if (boxes->dataType != FLOAT || scores->dataType != FLOAT) return false;

    const unsigned count = scores->inferDims.numElements;
    if (boxes->inferDims.numElements < count * 4 || labels->inferDims.numElements < count) {
        return false;
    }
    const float* b = static_cast<const float*>(boxes->buffer);
    const float* s = static_cast<const float*>(scores->buffer);
    const float W = static_cast<float>(networkInfo.width);
    const float H = static_cast<float>(networkInfo.height);
    const auto& thresholds = detectionParams.perClassPreclusterThreshold;

    for (unsigned i = 0; i < count; ++i) {
        const int64_t cls = labelAt(*labels, i);
        if (cls < 0 || cls >= static_cast<int64_t>(detectionParams.numClassesConfigured)) continue;
        const float threshold =
            static_cast<size_t>(cls) < thresholds.size() ? thresholds[cls] : 0.0f;
        if (s[i] < threshold) continue;

        const float x1 = clip01(b[4 * i + 0]), y1 = clip01(b[4 * i + 1]);
        const float x2 = clip01(b[4 * i + 2]), y2 = clip01(b[4 * i + 3]);
        if (x2 <= x1 || y2 <= y1) continue;

        NvDsInferObjectDetectionInfo obj{};
        obj.classId = static_cast<unsigned>(cls);
        obj.detectionConfidence = s[i];
        obj.left = x1 * W;
        obj.top = y1 * H;
        obj.width = (x2 - x1) * W;
        obj.height = (y2 - y1) * H;
        objectList.push_back(obj);
    }
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseChachkaDetr);
