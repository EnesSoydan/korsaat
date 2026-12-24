// Kareyi diskten okur ve modelin girişine hazırlar.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct Image {
    int width = 0, height = 0;
    std::vector<std::uint8_t> pixels;  // satır satır; her piksel mavi, yeşil, kırmızı
};

// Windows'un kendi resim okuyucusunu (WIC) kullanır; ek kitaplık gerekmez.
class ImageReader {
public:
    ImageReader();
    ~ImageReader();
    ImageReader(const ImageReader&) = delete;
    ImageReader& operator=(const ImageReader&) = delete;
    Image read(const std::wstring& path) const;

private:
    void* factory_ = nullptr;
};

// Kareyi iki yönlü doğrusal ara değerlemeyle büyütür, 0-1 arasına çeker, kanalları kırmızı, yeşil,
// mavi sırasıyla ayrı ayrı dizer. `out`, 3 x height x width sayıdır.
void prepare(const Image& image, int width, int height, float* out);
