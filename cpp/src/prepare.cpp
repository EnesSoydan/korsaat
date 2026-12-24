#include <algorithm>
#include <cmath>
#include <cstddef>

#include "image.h"

namespace {

// Hedefteki bir satır ya da sütunun kaynakta düştüğü iki komşu ve ikincisinin ağırlığı.
struct Mix {
    int first, second, weight;  // ağırlık 2048 üzerinden
};

constexpr int kOne = 2048;

std::vector<Mix> mixes(int from, int to) {
    std::vector<Mix> all(to);
    const double step = static_cast<double>(from) / to;
    for (int i = 0; i < to; ++i) {
        const double at = (i + 0.5) * step - 0.5;
        const int first = static_cast<int>(std::floor(at));
        const int weight = static_cast<int>(std::lround((at - first) * kOne));
        all[i] = {std::clamp(first, 0, from - 1), std::clamp(first + 1, 0, from - 1), weight};
    }
    return all;
}

}  // namespace

void prepare(const Image& image, int width, int height, float* out) {
    const std::vector<Mix> across = mixes(image.width, width), down = mixes(image.height, height);
    const std::size_t row = static_cast<std::size_t>(width);
    std::vector<int> wide(row * image.height);
    for (int color = 0; color < 3; ++color) {
        for (int y = 0; y < image.height; ++y) {  // önce her satır enine büyütülür
            const std::uint8_t* from = image.pixels.data() + 3ull * y * image.width + color;
            int* to = wide.data() + y * row;
            for (int x = 0; x < width; ++x) {
                const Mix& at = across[x];
                to[x] = from[3 * at.first] * (kOne - at.weight) + from[3 * at.second] * at.weight;
            }
        }
        // Sonra komşu iki satır karıştırılır. Ara sonuçların kesilme sırası OpenCV'ninkiyle aynıdır;
        // modelin eğitiminde kareler onunla büyütüldü, böylece her piksel aynı çıkar.
        float* plane = out + (2 - color) * row * height;
        for (int y = 0; y < height; ++y) {
            const int* above = wide.data() + down[y].first * row;
            const int* below = wide.data() + down[y].second * row;
            const int weight = down[y].weight;
            float* to = plane + y * row;
            for (int x = 0; x < width; ++x) {
                const int upper = (kOne - weight) * (above[x] >> 4) >> 16;
                const int lower = weight * (below[x] >> 4) >> 16;
                to[x] = static_cast<float>((upper + lower + 2) >> 2) / 255.0f;
            }
        }
    }
}
