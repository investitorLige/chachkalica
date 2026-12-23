/*
 * Person-region geometry and the per-frame merge of the two-stage person
 * pipelines, in plain C++ (no DeepStream types): the C++ twin of
 * dsrunner/regions.py, which mirrors chachak step for step. Kept header-only
 * and dependency-free so tests/test_gstplugin.py checks it against regions.py
 * through the extern "C" entry points in gstchachka.cpp.
 *
 * Rounding: Python's round() is round-half-to-even; std::nearbyint under the
 * default FE_TONEAREST mode is too.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <numeric>
#include <vector>

namespace chachka {

struct Box {
    double x1, y1, x2, y2;
};

/* (left, top, width, height) in whole frame pixels. */
using Region = std::array<int, 4>;

inline double boxArea(const Box& b) {
    return std::max(0.0, b.x2 - b.x1) * std::max(0.0, b.y2 - b.y1);
}

/* regions.drop_small */
inline std::vector<Box> dropSmall(const std::vector<Box>& boxes, double minArea) {
    if (minArea <= 0) return boxes;
    std::vector<Box> out;
    for (const auto& b : boxes) {
        if (boxArea(b) >= minArea) out.push_back(b);
    }
    return out;
}

/* regions.expand */
inline Box expand(Box b, double ratio, int frameW, int frameH) {
    if (ratio > 0) {
        const double dw = (b.x2 - b.x1) * ratio / 2.0;
        const double dh = (b.y2 - b.y1) * ratio / 2.0;
        b = {b.x1 - dw, b.y1 - dh, b.x2 + dw, b.y2 + dh};
    }
    return {std::max(0.0, b.x1), std::max(0.0, b.y1),
            std::min(static_cast<double>(frameW), b.x2),
            std::min(static_cast<double>(frameH), b.y2)};
}

/* regions._grow */
inline void growSide(double& lo, double& hi, double total, double minSize) {
    if (hi - lo >= minSize) return;
    const double center = (lo + hi) / 2.0;
    const double half = std::min(minSize, total) / 2.0;
    lo = center - half;
    hi = center + half;
    if (lo < 0) {
        hi -= lo;
        lo = 0.0;
    }
    if (hi > total) {
        lo -= hi - total;
        hi = total;
    }
    lo = std::max(0.0, lo);
}

/* regions.grow */
inline Box grow(Box b, double minSize, int frameW, int frameH) {
    growSide(b.x1, b.x2, frameW, minSize);
    growSide(b.y1, b.y2, frameH, minSize);
    return b;
}

/* regions.to_pixels */
inline Region toPixels(const Box& b, int frameW, int frameH) {
    const int ix1 = static_cast<int>(std::max(0.0, std::min(std::nearbyint(b.x1), frameW - 1.0)));
    const int iy1 = static_cast<int>(std::max(0.0, std::min(std::nearbyint(b.y1), frameH - 1.0)));
    const int ix2 = static_cast<int>(std::max(ix1 + 1.0, std::min(std::nearbyint(b.x2), 1.0 * frameW)));
    const int iy2 = static_cast<int>(std::max(iy1 + 1.0, std::min(std::nearbyint(b.y2), 1.0 * frameH)));
    return {ix1, iy1, ix2 - ix1, iy2 - iy1};
}

/* regions.person_regions: the crops people_detect_first feeds the model. */
inline std::vector<Region> personRegions(const std::vector<Box>& boxes, int frameW, int frameH,
                                         double expandRatio, double minBoxSize,
                                         double minPersonBoxArea) {
    std::vector<Region> out;
    for (const auto& b : dropSmall(boxes, minPersonBoxArea)) {
        Box r = expand(b, expandRatio, frameW, frameH);
        if (minBoxSize > 0) r = grow(r, minBoxSize, frameW, frameH);
        const Region px = toPixels(r, frameW, frameH);
        if (px[2] < 1 || px[3] < 1) continue;
        out.push_back(px);
    }
    return out;
}

/* regions.gate_region: people_gate_full's one whole-frame region. */
inline std::vector<Region> gateRegion(const std::vector<Box>& boxes, int frameW, int frameH,
                                      double minPersonBoxArea) {
    if (!dropSmall(boxes, minPersonBoxArea).empty()) return {Region{0, 0, frameW, frameH}};
    return {};
}

/* regions.overlap_nms (boxes._class_aware_overlap_nms): greedy by score; a
 * same-class box is a duplicate when its IoU or its overlap over the smaller
 * box reaches threshold. Returns kept indices in score order (stable on ties). */
inline std::vector<int> overlapNms(const std::vector<Box>& boxes, const std::vector<double>& scores,
                                   const std::vector<int>& classes, double threshold) {
    const int n = static_cast<int>(boxes.size());
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return -scores[a] < -scores[b]; });
    std::vector<double> areas(n);
    for (int i = 0; i < n; ++i) areas[i] = boxArea(boxes[i]);
    const double eps = DBL_EPSILON;
    std::vector<int> keep;
    std::vector<char> gone(n, 0);
    for (int oi = 0; oi < n; ++oi) {
        const int cur = order[oi];
        if (gone[cur]) continue;
        keep.push_back(cur);
        for (int oj = oi + 1; oj < n; ++oj) {
            const int o = order[oj];
            if (gone[o] || classes[o] != classes[cur]) continue;
            const double iw = std::max(0.0, std::min(boxes[cur].x2, boxes[o].x2) -
                                                std::max(boxes[cur].x1, boxes[o].x1));
            const double ih = std::max(0.0, std::min(boxes[cur].y2, boxes[o].y2) -
                                                std::max(boxes[cur].y1, boxes[o].y1));
            const double inter = iw * ih;
            const double iou = inter / std::max(areas[cur] + areas[o] - inter, eps);
            const double contained = inter / std::max(std::min(areas[cur], areas[o]), eps);
            if (iou >= threshold || contained >= threshold) gone[o] = 1;
        }
    }
    return keep;
}

}  // namespace chachka
