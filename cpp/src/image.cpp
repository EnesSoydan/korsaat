#include "image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#define NOMINMAX
#include <wincodec.h>
#include <windows.h>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;

namespace {

void check(HRESULT result, const char* step) {
    if (FAILED(result)) throw std::runtime_error(std::string("Resim okunamadi: ") + step);
}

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

ImageReader::ImageReader() {
    check(CoInitializeEx(nullptr, COINIT_MULTITHREADED), "COM");
    IWICImagingFactory* factory = nullptr;
    check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                           IID_PPV_ARGS(&factory)),
          "WIC");
    factory_ = factory;
}

ImageReader::~ImageReader() {
    static_cast<IWICImagingFactory*>(factory_)->Release();
    CoUninitialize();
}

Image ImageReader::read(const std::wstring& path) const {
    auto* factory = static_cast<IWICImagingFactory*>(factory_);
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                             WICDecodeMetadataCacheOnDemand, &decoder),
          "dosya");
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, &frame), "kare");
    ComPtr<IWICFormatConverter> colors;
    check(factory->CreateFormatConverter(&colors), "renk");
    check(colors->Initialize(frame.Get(), GUID_WICPixelFormat24bppBGR, WICBitmapDitherTypeNone,
                             nullptr, 0.0, WICBitmapPaletteTypeCustom),
          "renk");
    UINT width = 0, height = 0;
    check(colors->GetSize(&width, &height), "boyut");
    Image image{static_cast<int>(width), static_cast<int>(height), {}};
    image.pixels.resize(3ull * width * height);
    check(colors->CopyPixels(nullptr, 3 * width, static_cast<UINT>(image.pixels.size()),
                             image.pixels.data()),
          "piksel");
    return image;
}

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
