// Kareyi büyütmenin ve kutuları seçmenin denemeleri. Ekran kartı ve TensorRT gerekmez.
#include <cmath>
#include <cstdio>
#include <vector>

#include "boxes.h"
#include "image.h"

namespace {

int failed = 0;

void expect(bool right, const char* what) {
    if (!right) {
        std::printf("YANLIŞ: %s\n", what);
        ++failed;
    }
}

bool near(float a, float b) { return std::abs(a - b) < 1e-4f; }

// Aday kutuları modelin verdiği sıraya dizer: önce bütün x'ler, sonra y'ler...
std::vector<float> table(const std::vector<std::vector<float>>& boxes) {
    std::vector<float> raw;
    for (std::size_t row = 0; row < 5; ++row) {
        for (const auto& box : boxes) raw.push_back(box[row]);
    }
    return raw;
}

std::vector<Box> read(const std::vector<std::vector<float>>& boxes, float scale = 1) {
    return read_boxes(table(boxes).data(), boxes.size(), {}, scale, 384, 288);
}

// Rastgele 5x4 bir kare ve OpenCV'nin (cv2.resize, INTER_LINEAR) onu 8x7'ye büyütmüş hâli.
const Image kSmall{5, 4, {
    168, 229, 184, 171, 238, 171, 20, 206, 245, 153, 204, 5, 37, 53, 213,
    206, 192, 173, 6, 120, 63, 96, 236, 131, 118, 4, 87, 161, 124, 71,
    42, 73, 237, 16, 194, 250, 10, 103, 206, 13, 143, 2, 38, 71, 133,
    118, 36, 98, 196, 35, 57, 146, 50, 179, 145, 104, 206, 53, 141, 33,
}};
const std::vector<int> kRed{
    184, 178, 175, 222, 170, 20, 122, 213,
    180, 159, 137, 182, 151, 45, 106, 162,
    174, 128, 75, 118, 121, 85, 81, 81,
    205, 184, 157, 165, 130, 52, 77, 102,
    227, 231, 234, 214, 145, 28, 78, 126,
    148, 138, 130, 169, 171, 137, 97, 68,
    98, 80, 65, 141, 187, 204, 109, 33,
};
const std::vector<int> kBlue{
    168, 169, 161, 67, 61, 145, 88, 37,
    182, 151, 108, 67, 76, 135, 107, 81,
    203, 122, 22, 68, 100, 119, 138, 152,
    124, 75, 14, 40, 57, 65, 85, 100,
    47, 39, 28, 23, 20, 22, 32, 39,
    91, 109, 130, 108, 97, 98, 69, 48,
    118, 152, 193, 161, 145, 145, 93, 53,
};

bool same(const float* plane, const std::vector<int>& expected) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::lround(plane[i] * 255) != expected[i]) return false;
    }
    return true;
}

}  // namespace

int main() {
    std::vector<float> big(3 * 8 * 7);
    prepare(kSmall, 8, 7, big.data());
    expect(same(big.data(), kRed), "ilk düzlem kırmızı, OpenCV'yle aynı");
    expect(same(big.data() + 2 * 8 * 7, kBlue), "son düzlem mavi, OpenCV'yle aynı");

    const auto one = read({{100, 80, 20, 40, 0.9f}}, 2);
    expect(one.size() == 1, "tek kutu okunur");
    expect(near(one[0].x1, 45) && near(one[0].y1, 30) && near(one[0].x2, 55) && near(one[0].y2, 50),
           "kutu karenin ölçeğine döner");

    expect(read({{100, 80, 20, 40, 0.05f}}).empty(), "eşikteki kutu atılır");
    expect(read({{100, 80, 20, 40, 0.06f}}).size() == 1, "eşiği geçen kutu kalır");

    // Üç kutu: ikincisi birincinin neredeyse üstünde, üçüncüsü ayrı yerde. En güvenli olan kalır.
    const auto two = read({{100, 80, 20, 40, 0.6f}, {101, 80, 20, 40, 0.8f}, {200, 80, 20, 40, 0.3f}});
    expect(two.size() == 2, "üst üste binen elenir");
    expect(near(two[0].score, 0.8f) && near(two[1].score, 0.3f), "en güvenliden başlar");

    // Yan yana iki insan: ortak alan üçte bir, ikisi de kalmalı.
    expect(read({{100, 80, 20, 40, 0.8f}, {110, 80, 20, 40, 0.7f}}).size() == 2,
           "yan yana duranlar elenmez");

    const auto edge = read({{2, 280, 20, 40, 0.9f}});
    expect(near(edge[0].x1, 0) && near(edge[0].y2, 288), "kutu kareden taşmaz");

    std::printf("%s\n", failed ? "bozuk" : "tamam");
    return failed ? 1 : 0;
}
