// Kutu hesabının denemeleri. Ekran kartı ve TensorRT gerekmez.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/boxes.h"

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

}  // namespace

int main() {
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
