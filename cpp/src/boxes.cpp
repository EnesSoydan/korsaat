#include "boxes.h"

#include <algorithm>
#include <cstddef>

namespace {

float overlap(const Box& a, const Box& b) {
    const float width = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    const float height = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    if (width <= 0 || height <= 0) return 0;
    const float shared = width * height;
    const float areas = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1);
    return shared / (areas - shared);
}

}  // namespace

std::vector<Box> read_boxes(const float* raw, std::size_t candidates, const Limits& limits,
                            float scale, float width, float height) {
    const float *x = raw, *y = raw + candidates, *w = raw + 2 * candidates,
                *h = raw + 3 * candidates, *score = raw + 4 * candidates;
    std::vector<Box> sure;
    for (std::size_t i = 0; i < candidates; ++i) {
        if (score[i] <= limits.score) continue;
        sure.push_back({x[i] - w[i] / 2, y[i] - h[i] / 2, x[i] + w[i] / 2, y[i] + h[i] / 2, score[i]});
    }
    std::stable_sort(sure.begin(), sure.end(),
                     [](const Box& a, const Box& b) { return a.score > b.score; });

    std::vector<Box> kept;
    for (const Box& box : sure) {
        const bool covered = std::any_of(kept.begin(), kept.end(), [&](const Box& other) {
            return overlap(box, other) > limits.overlap;
        });
        if (covered) continue;
        kept.push_back(box);
        if (kept.size() == limits.most) break;
    }
    for (Box& box : kept) {
        box.x1 = std::clamp(box.x1 / scale, 0.0f, width);
        box.x2 = std::clamp(box.x2 / scale, 0.0f, width);
        box.y1 = std::clamp(box.y1 / scale, 0.0f, height);
        box.y2 = std::clamp(box.y2 / scale, 0.0f, height);
    }
    return kept;
}
