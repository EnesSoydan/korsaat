#include "image.h"

#include <stdexcept>
#include <string>

#define NOMINMAX
#include <wincodec.h>
#include <windows.h>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;

namespace {

void check(HRESULT result, const char* step) {
    if (FAILED(result)) throw std::runtime_error(std::string("Resim okunamadı: ") + step);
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
