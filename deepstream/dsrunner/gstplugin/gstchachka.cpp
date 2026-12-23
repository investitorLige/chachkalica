/*
 * libnvdsgst_chachka.so: the two metadata-only GStreamer elements of the
 * Chackalica person pipelines (people_detect_first, people_gate_full) on
 * DeepStream 9.1. They sit around the second nvinferserver:
 *
 *   nvinferserver (person detector, unique_id 1, full frame)
 *     ! chachkaregions   person objects -> region objects (class 9999), exactly
 *                        as chachak crops them (chachka_regions.hpp)
 *     ! nvinferserver    (the model, unique_id 2, PROCESS_MODE_CLIP_OBJECTS on
 *                        gie 1 / class 9999: it crops every region from the
 *                        full-resolution frame and batches them)
 *     ! chachkamerge     the model's boxes (already in frame pixels) merged per
 *                        frame with chachak's class-aware NMS; region objects
 *                        (and person objects, unless kept) removed
 *     ! nvtracker ...
 *
 * Neither touches pixels: both run in place on the NvDsBatchMeta. Install with
 * GST_PLUGIN_PATH=<dir of this .so>.
 *
 * The extern "C" chachka_* functions at the bottom expose the geometry for
 * tests (tests/test_gstplugin.py compares them with dsrunner/regions.py).
 */

#include <gst/base/gstbasetransform.h>
#include <gst/gst.h>

#include <cstring>
#include <vector>

#include "gstnvdsmeta.h"
#include "nvbufsurface.h"
#include "nvdsmeta.h"

#include "chachka_regions.hpp"

#ifndef PACKAGE
#define PACKAGE "nvdsgst_chachka"
#endif
#define CHACHKA_VERSION "1.0"

static const int kDefaultRegionClass = 9999;

static GstStaticPadTemplate sink_template =
    GST_STATIC_PAD_TEMPLATE("sink", GST_PAD_SINK, GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);
static GstStaticPadTemplate src_template =
    GST_STATIC_PAD_TEMPLATE("src", GST_PAD_SRC, GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);

/* The surface size of each frame of the batch: what nvinferserver crops from and
 * what object rects are measured in. */
static bool surface_size(GstBuffer* buf, NvDsFrameMeta* frame, int& w, int& h) {
    GstMapInfo info;
    if (!gst_buffer_map(buf, &info, GST_MAP_READ)) return false;
    bool ok = false;
    auto* surf = reinterpret_cast<NvBufSurface*>(info.data);
    if (surf && frame->batch_id < surf->numFilled) {
        w = static_cast<int>(surf->surfaceList[frame->batch_id].width);
        h = static_cast<int>(surf->surfaceList[frame->batch_id].height);
        ok = w > 0 && h > 0;
    }
    gst_buffer_unmap(buf, &info);
    if (!ok && frame->source_frame_width > 0 && frame->source_frame_height > 0) {
        w = static_cast<int>(frame->source_frame_width);
        h = static_cast<int>(frame->source_frame_height);
        ok = true;
    }
    return ok;
}

/* ───────────────────────────── chachkaregions ───────────────────────────── */

enum RegionMode { MODE_CROPS = 0, MODE_GATE = 1 };

#define CHACHKA_TYPE_REGION_MODE (chachka_region_mode_get_type())
static GType chachka_region_mode_get_type(void) {
    static GType type = 0;
    if (!type) {
        static const GEnumValue values[] = {
            {MODE_CROPS, "people_detect_first: one region per (expanded, grown) person", "crops"},
            {MODE_GATE, "people_gate_full: the whole frame when any person is found", "gate"},
            {0, nullptr, nullptr}};
        type = g_enum_register_static("ChachkaRegionMode", values);
    }
    return type;
}

typedef struct {
    GstBaseTransform parent;
    gint mode;
    guint detector_gie_id;
    gint person_class_id;
    gint region_class_id;
    gdouble expand_ratio;
    gdouble min_box_size;
    gdouble min_person_box_area;
    gboolean keep_people;
} ChachkaRegions;

typedef struct {
    GstBaseTransformClass parent_class;
} ChachkaRegionsClass;

G_DEFINE_TYPE(ChachkaRegions, chachka_regions, GST_TYPE_BASE_TRANSFORM)

enum {
    R_PROP_0,
    R_PROP_MODE,
    R_PROP_DETECTOR_GIE_ID,
    R_PROP_PERSON_CLASS_ID,
    R_PROP_REGION_CLASS_ID,
    R_PROP_EXPAND_RATIO,
    R_PROP_MIN_BOX_SIZE,
    R_PROP_MIN_PERSON_BOX_AREA,
    R_PROP_KEEP_PEOPLE,
};

static void chachka_regions_set_property(GObject* object, guint id, const GValue* value,
                                         GParamSpec* pspec) {
    auto* self = reinterpret_cast<ChachkaRegions*>(object);
    switch (id) {
        case R_PROP_MODE: self->mode = g_value_get_enum(value); break;
        case R_PROP_DETECTOR_GIE_ID: self->detector_gie_id = g_value_get_uint(value); break;
        case R_PROP_PERSON_CLASS_ID: self->person_class_id = g_value_get_int(value); break;
        case R_PROP_REGION_CLASS_ID: self->region_class_id = g_value_get_int(value); break;
        case R_PROP_EXPAND_RATIO: self->expand_ratio = g_value_get_double(value); break;
        case R_PROP_MIN_BOX_SIZE: self->min_box_size = g_value_get_double(value); break;
        case R_PROP_MIN_PERSON_BOX_AREA: self->min_person_box_area = g_value_get_double(value); break;
        case R_PROP_KEEP_PEOPLE: self->keep_people = g_value_get_boolean(value); break;
        default: G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, pspec);
    }
}

static void chachka_regions_get_property(GObject* object, guint id, GValue* value,
                                         GParamSpec* pspec) {
    auto* self = reinterpret_cast<ChachkaRegions*>(object);
    switch (id) {
        case R_PROP_MODE: g_value_set_enum(value, self->mode); break;
        case R_PROP_DETECTOR_GIE_ID: g_value_set_uint(value, self->detector_gie_id); break;
        case R_PROP_PERSON_CLASS_ID: g_value_set_int(value, self->person_class_id); break;
        case R_PROP_REGION_CLASS_ID: g_value_set_int(value, self->region_class_id); break;
        case R_PROP_EXPAND_RATIO: g_value_set_double(value, self->expand_ratio); break;
        case R_PROP_MIN_BOX_SIZE: g_value_set_double(value, self->min_box_size); break;
        case R_PROP_MIN_PERSON_BOX_AREA: g_value_set_double(value, self->min_person_box_area); break;
        case R_PROP_KEEP_PEOPLE: g_value_set_boolean(value, self->keep_people); break;
        default: G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, pspec);
    }
}

static GstFlowReturn chachka_regions_transform_ip(GstBaseTransform* trans, GstBuffer* buf) {
    auto* self = reinterpret_cast<ChachkaRegions*>(trans);
    NvDsBatchMeta* batch = gst_buffer_get_nvds_batch_meta(buf);
    if (!batch) return GST_FLOW_OK;

    nvds_acquire_meta_lock(batch);
    for (NvDsFrameMetaList* fl = batch->frame_meta_list; fl; fl = fl->next) {
        auto* frame = static_cast<NvDsFrameMeta*>(fl->data);
        std::vector<chachka::Box> people;
        std::vector<NvDsObjectMeta*> personObjs;
        for (NvDsObjectMetaList* ol = frame->obj_meta_list; ol; ol = ol->next) {
            auto* obj = static_cast<NvDsObjectMeta*>(ol->data);
            if (obj->unique_component_id != static_cast<gint>(self->detector_gie_id) ||
                obj->class_id != self->person_class_id) {
                continue;
            }
            const auto& r = obj->rect_params;
            people.push_back({r.left, r.top, r.left + r.width, r.top + r.height});
            personObjs.push_back(obj);
        }
        if (people.empty()) continue;

        int fw = 0, fh = 0;
        if (!surface_size(buf, frame, fw, fh)) {
            GST_WARNING_OBJECT(self, "no frame size for frame %u; skipped", frame->frame_num);
            continue;
        }
        // Detector boxes come back clipped to the frame by our parser; clip again
        // as chachak's Detector does before its own geometry.
        for (auto& b : people) {
            b.x1 = std::min(std::max(b.x1, 0.0), 1.0 * fw);
            b.x2 = std::min(std::max(b.x2, 0.0), 1.0 * fw);
            b.y1 = std::min(std::max(b.y1, 0.0), 1.0 * fh);
            b.y2 = std::min(std::max(b.y2, 0.0), 1.0 * fh);
        }
        const auto regions =
            self->mode == MODE_GATE
                ? chachka::gateRegion(people, fw, fh, self->min_person_box_area)
                : chachka::personRegions(people, fw, fh, self->expand_ratio, self->min_box_size,
                                         self->min_person_box_area);
        for (const auto& reg : regions) {
            NvDsObjectMeta* obj = nvds_acquire_obj_meta_from_pool(batch);
            obj->unique_component_id = static_cast<gint>(self->detector_gie_id);
            obj->class_id = self->region_class_id;
            obj->object_id = UNTRACKED_OBJECT_ID;
            // Below any tracker's minDetectorConfidence: never starts a track.
            obj->confidence = 0.0f;
            obj->rect_params.left = static_cast<float>(reg[0]);
            obj->rect_params.top = static_cast<float>(reg[1]);
            obj->rect_params.width = static_cast<float>(reg[2]);
            obj->rect_params.height = static_cast<float>(reg[3]);
            obj->rect_params.border_width = 0;
            obj->rect_params.has_bg_color = 0;
            obj->detector_bbox_info.org_bbox_coords.left = obj->rect_params.left;
            obj->detector_bbox_info.org_bbox_coords.top = obj->rect_params.top;
            obj->detector_bbox_info.org_bbox_coords.width = obj->rect_params.width;
            obj->detector_bbox_info.org_bbox_coords.height = obj->rect_params.height;
            g_strlcpy(obj->obj_label, "region", MAX_LABEL_SIZE);
            obj->text_params.display_text = nullptr;
            nvds_add_obj_meta_to_frame(frame, obj, nullptr);
        }
        if (!self->keep_people) {
            for (auto* obj : personObjs) nvds_remove_obj_meta_from_frame(frame, obj);
        }
    }
    nvds_release_meta_lock(batch);
    return GST_FLOW_OK;
}

static void chachka_regions_class_init(ChachkaRegionsClass* klass) {
    GObjectClass* gobject_class = G_OBJECT_CLASS(klass);
    GstElementClass* element_class = GST_ELEMENT_CLASS(klass);
    GstBaseTransformClass* bt_class = GST_BASE_TRANSFORM_CLASS(klass);
    gobject_class->set_property = chachka_regions_set_property;
    gobject_class->get_property = chachka_regions_get_property;
    bt_class->transform_ip = GST_DEBUG_FUNCPTR(chachka_regions_transform_ip);

    const auto rw = static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS);
    g_object_class_install_property(gobject_class, R_PROP_MODE,
        g_param_spec_enum("mode", "Mode", "crops (people_detect_first) or gate (people_gate_full)",
                          CHACHKA_TYPE_REGION_MODE, MODE_CROPS, rw));
    g_object_class_install_property(gobject_class, R_PROP_DETECTOR_GIE_ID,
        g_param_spec_uint("detector-gie-id", "Detector GIE id",
                          "unique_id of the person detector's nvinferserver; regions carry it too",
                          0, G_MAXUINT, 1, rw));
    g_object_class_install_property(gobject_class, R_PROP_PERSON_CLASS_ID,
        g_param_spec_int("person-class-id", "Person class id", "The detector's person class",
                         0, G_MAXINT, 0, rw));
    g_object_class_install_property(gobject_class, R_PROP_REGION_CLASS_ID,
        g_param_spec_int("region-class-id", "Region class id",
                         "class_id of region objects (the second stage's operate_on_class_ids)",
                         0, G_MAXINT, kDefaultRegionClass, rw));
    g_object_class_install_property(gobject_class, R_PROP_EXPAND_RATIO,
        g_param_spec_double("expand-ratio", "Expand ratio",
                            "Pad each person box by this share of its sides (half per side)",
                            0.0, 100.0, 0.0, rw));
    g_object_class_install_property(gobject_class, R_PROP_MIN_BOX_SIZE,
        g_param_spec_double("min-box-size", "Min box size",
                            "Grow a region side shorter than this (frame pixels) with real pixels",
                            0.0, 1e6, 0.0, rw));
    g_object_class_install_property(gobject_class, R_PROP_MIN_PERSON_BOX_AREA,
        g_param_spec_double("min-person-box-area", "Min person box area",
                            "Drop people whose box area (frame pixels) is under this",
                            0.0, 1e12, 0.0, rw));
    g_object_class_install_property(gobject_class, R_PROP_KEEP_PEOPLE,
        g_param_spec_boolean("keep-people", "Keep people",
                             "Leave the person objects on the frame (default: removed)",
                             FALSE, rw));

    gst_element_class_set_static_metadata(element_class, "Chachka person regions",
        "Filter/Metadata", "Person boxes -> model regions, as Chackalica's chachak crops them",
        "Chachka");
    gst_element_class_add_static_pad_template(element_class, &sink_template);
    gst_element_class_add_static_pad_template(element_class, &src_template);
}

static void chachka_regions_init(ChachkaRegions* self) {
    self->mode = MODE_CROPS;
    self->detector_gie_id = 1;
    self->person_class_id = 0;
    self->region_class_id = kDefaultRegionClass;
    self->expand_ratio = 0.0;
    self->min_box_size = 0.0;
    self->min_person_box_area = 0.0;
    self->keep_people = FALSE;
    gst_base_transform_set_in_place(GST_BASE_TRANSFORM(self), TRUE);
    gst_base_transform_set_passthrough(GST_BASE_TRANSFORM(self), TRUE);
}

/* ───────────────────────────── chachkamerge ────────────────────────────── */

typedef struct {
    GstBaseTransform parent;
    guint model_gie_id;
    guint region_gie_id;
    gint region_class_id;
    gdouble nms_iou;
} ChachkaMerge;

typedef struct {
    GstBaseTransformClass parent_class;
} ChachkaMergeClass;

G_DEFINE_TYPE(ChachkaMerge, chachka_merge, GST_TYPE_BASE_TRANSFORM)

enum {
    M_PROP_0,
    M_PROP_MODEL_GIE_ID,
    M_PROP_REGION_GIE_ID,
    M_PROP_REGION_CLASS_ID,
    M_PROP_NMS_IOU,
};

static void chachka_merge_set_property(GObject* object, guint id, const GValue* value,
                                       GParamSpec* pspec) {
    auto* self = reinterpret_cast<ChachkaMerge*>(object);
    switch (id) {
        case M_PROP_MODEL_GIE_ID: self->model_gie_id = g_value_get_uint(value); break;
        case M_PROP_REGION_GIE_ID: self->region_gie_id = g_value_get_uint(value); break;
        case M_PROP_REGION_CLASS_ID: self->region_class_id = g_value_get_int(value); break;
        case M_PROP_NMS_IOU: self->nms_iou = g_value_get_double(value); break;
        default: G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, pspec);
    }
}

static void chachka_merge_get_property(GObject* object, guint id, GValue* value,
                                       GParamSpec* pspec) {
    auto* self = reinterpret_cast<ChachkaMerge*>(object);
    switch (id) {
        case M_PROP_MODEL_GIE_ID: g_value_set_uint(value, self->model_gie_id); break;
        case M_PROP_REGION_GIE_ID: g_value_set_uint(value, self->region_gie_id); break;
        case M_PROP_REGION_CLASS_ID: g_value_set_int(value, self->region_class_id); break;
        case M_PROP_NMS_IOU: g_value_set_double(value, self->nms_iou); break;
        default: G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, pspec);
    }
}

static GstFlowReturn chachka_merge_transform_ip(GstBaseTransform* trans, GstBuffer* buf) {
    auto* self = reinterpret_cast<ChachkaMerge*>(trans);
    NvDsBatchMeta* batch = gst_buffer_get_nvds_batch_meta(buf);
    if (!batch) return GST_FLOW_OK;

    nvds_acquire_meta_lock(batch);
    for (NvDsFrameMetaList* fl = batch->frame_meta_list; fl; fl = fl->next) {
        auto* frame = static_cast<NvDsFrameMeta*>(fl->data);
        std::vector<NvDsObjectMeta*> dets, drop;
        std::vector<chachka::Box> boxes;
        std::vector<double> scores;
        std::vector<int> classes;
        for (NvDsObjectMetaList* ol = frame->obj_meta_list; ol; ol = ol->next) {
            auto* obj = static_cast<NvDsObjectMeta*>(ol->data);
            if (obj->unique_component_id == static_cast<gint>(self->region_gie_id) &&
                obj->class_id == self->region_class_id) {
                drop.push_back(obj);
            } else if (obj->unique_component_id == static_cast<gint>(self->model_gie_id)) {
                const auto& r = obj->rect_params;
                dets.push_back(obj);
                boxes.push_back({r.left, r.top, r.left + r.width, r.top + r.height});
                scores.push_back(obj->confidence);
                classes.push_back(obj->class_id);
            }
        }
        if (!dets.empty()) {
            std::vector<char> kept(dets.size(), 0);
            for (int i : chachka::overlapNms(boxes, scores, classes, self->nms_iou)) kept[i] = 1;
            for (size_t i = 0; i < dets.size(); ++i) {
                // The region they came from is about to go back to the pool.
                dets[i]->parent = nullptr;
                if (!kept[i]) drop.push_back(dets[i]);
            }
        }
        for (auto* obj : drop) {
            for (NvDsObjectMetaList* ol = frame->obj_meta_list; ol; ol = ol->next) {
                auto* other = static_cast<NvDsObjectMeta*>(ol->data);
                if (other->parent == obj) other->parent = nullptr;
            }
            nvds_remove_obj_meta_from_frame(frame, obj);
        }
    }
    nvds_release_meta_lock(batch);
    return GST_FLOW_OK;
}

static void chachka_merge_class_init(ChachkaMergeClass* klass) {
    GObjectClass* gobject_class = G_OBJECT_CLASS(klass);
    GstElementClass* element_class = GST_ELEMENT_CLASS(klass);
    GstBaseTransformClass* bt_class = GST_BASE_TRANSFORM_CLASS(klass);
    gobject_class->set_property = chachka_merge_set_property;
    gobject_class->get_property = chachka_merge_get_property;
    bt_class->transform_ip = GST_DEBUG_FUNCPTR(chachka_merge_transform_ip);

    const auto rw = static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS);
    g_object_class_install_property(gobject_class, M_PROP_MODEL_GIE_ID,
        g_param_spec_uint("model-gie-id", "Model GIE id",
                          "unique_id of the model's (second) nvinferserver", 0, G_MAXUINT, 2, rw));
    g_object_class_install_property(gobject_class, M_PROP_REGION_GIE_ID,
        g_param_spec_uint("region-gie-id", "Region GIE id",
                          "unique_id the region objects carry (the detector's)", 0, G_MAXUINT, 1, rw));
    g_object_class_install_property(gobject_class, M_PROP_REGION_CLASS_ID,
        g_param_spec_int("region-class-id", "Region class id", "class_id of region objects",
                         0, G_MAXINT, kDefaultRegionClass, rw));
    g_object_class_install_property(gobject_class, M_PROP_NMS_IOU,
        g_param_spec_double("nms-iou", "NMS IoU",
                            "Same-class boxes whose IoU or overlap over the smaller box reaches "
                            "this are duplicates (chachak merge_nms_iou)",
                            0.0, 1.0, 0.5, rw));

    gst_element_class_set_static_metadata(element_class, "Chachka region merge",
        "Filter/Metadata", "Merges a region model's boxes per frame (class-aware NMS) and "
        "removes the region objects", "Chachka");
    gst_element_class_add_static_pad_template(element_class, &sink_template);
    gst_element_class_add_static_pad_template(element_class, &src_template);
}

static void chachka_merge_init(ChachkaMerge* self) {
    self->model_gie_id = 2;
    self->region_gie_id = 1;
    self->region_class_id = kDefaultRegionClass;
    self->nms_iou = 0.5;
    gst_base_transform_set_in_place(GST_BASE_TRANSFORM(self), TRUE);
    gst_base_transform_set_passthrough(GST_BASE_TRANSFORM(self), TRUE);
}

/* ───────────────────────────── plugin ──────────────────────────────────── */

static gboolean plugin_init(GstPlugin* plugin) {
    return gst_element_register(plugin, "chachkaregions", GST_RANK_NONE,
                                chachka_regions_get_type()) &&
           gst_element_register(plugin, "chachkamerge", GST_RANK_NONE, chachka_merge_get_type());
}

GST_PLUGIN_DEFINE(GST_VERSION_MAJOR, GST_VERSION_MINOR, nvdsgst_chachka,
                  "Chackalica person-pipeline stages for DeepStream", plugin_init,
                  CHACHKA_VERSION, "Apache 2.0", "Chackalica", "Chackalica")

/* ───────────────────────────── test entry points ───────────────────────── */

extern "C" {

/* boxes: n x (x1, y1, x2, y2) frame pixels. out: room for 4 * n ints. Returns
 * the number of regions written. gate != 0: people_gate_full. */
int chachka_person_regions(const double* boxes, int n, int frame_w, int frame_h,
                           double expand_ratio, double min_box_size, double min_person_box_area,
                           int gate, int* out) {
    std::vector<chachka::Box> v;
    for (int i = 0; i < n; ++i) {
        v.push_back({boxes[4 * i], boxes[4 * i + 1], boxes[4 * i + 2], boxes[4 * i + 3]});
    }
    const auto regs = gate ? chachka::gateRegion(v, frame_w, frame_h, min_person_box_area)
                           : chachka::personRegions(v, frame_w, frame_h, expand_ratio,
                                                    min_box_size, min_person_box_area);
    for (size_t i = 0; i < regs.size(); ++i) std::memcpy(out + 4 * i, regs[i].data(), 4 * sizeof(int));
    return static_cast<int>(regs.size());
}

/* Returns the number of kept indices written to keep (room for n). */
int chachka_overlap_nms(const double* boxes, const double* scores, const int* classes, int n,
                        double threshold, int* keep) {
    std::vector<chachka::Box> v;
    for (int i = 0; i < n; ++i) {
        v.push_back({boxes[4 * i], boxes[4 * i + 1], boxes[4 * i + 2], boxes[4 * i + 3]});
    }
    const auto k = chachka::overlapNms(v, std::vector<double>(scores, scores + n),
                                       std::vector<int>(classes, classes + n), threshold);
    for (size_t i = 0; i < k.size(); ++i) keep[i] = k[i];
    return static_cast<int>(k.size());
}

}  // extern "C"
