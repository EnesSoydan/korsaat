// Modelin ham çıktısından kutulara: güven eşiği, üst üste binenleri eleme, kareye geri ölçekleme.
#pragma once

#include <cstddef>
#include <vector>

struct Box {
    float x1, y1, x2, y2, score;
};

struct Limits {
    float score = 0.05f;    // bundan düşük güvenli kutu atılır
    float overlap = 0.5f;   // daha güvenli bir kutuyla IoU'su bundan büyük olan atılır
    std::size_t most = 1000;
};

// `raw`, 5 satırlık bir tablodur: merkez x, merkez y, en, boy ve güven; her sütun bir aday kutu.
// `scale`, karenin modele girerken kaç kat büyütüldüğüdür; kutular `width` x `height` kareye taşmaz.
std::vector<Box> read_boxes(const float* raw, std::size_t candidates, const Limits& limits,
                            float scale, float width, float height);
