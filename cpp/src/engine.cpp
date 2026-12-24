#include "engine.h"

#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "TensorRT: " << message << '\n';
    }
};

void check(cudaError_t result, const char* step) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string("Ekran kartı: ") + step + ": " +
                                 cudaGetErrorString(result));
    }
}

template <typename T>
T* need(T* pointer, const char* step) {
    if (!pointer) throw std::runtime_error(std::string("Model yüklenemedi: ") + step);
    return pointer;
}

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::vector<char> bytes(std::filesystem::file_size(path));
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("Model dosyası okunamadı.");
    }
    return bytes;
}

// Dosyanın başında modeli anlatan bir JSON olabilir: dört baytlık uzunluk, ardından metin.
std::size_t header_size(const std::vector<char>& bytes) {
    std::uint32_t length = 0;
    if (bytes.size() <= sizeof length) return 0;
    std::memcpy(&length, bytes.data(), sizeof length);
    const std::size_t end = sizeof length + length;
    const bool json = end < bytes.size() && bytes[sizeof length] == '{' && bytes[end - 1] == '}';
    return json ? end : 0;
}

// Ekran kartına hızlı kopyalanan bellek ile karttaki karşılığı.
struct Buffer {
    float *host = nullptr, *device = nullptr;
    std::size_t bytes = 0;

    void open(std::size_t count) {
        bytes = count * sizeof(float);
        check(cudaMallocHost(reinterpret_cast<void**>(&host), bytes), "bellek");
        check(cudaMalloc(reinterpret_cast<void**>(&device), bytes), "bellek");
    }
    ~Buffer() {
        cudaFreeHost(host);
        cudaFree(device);
    }
};

}  // namespace

struct Engine::Parts {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    Buffer in, out;
    cudaStream_t stream = nullptr;
    int width = 0, height = 0;
    std::size_t candidates = 0;

    ~Parts() {
        if (stream) cudaStreamDestroy(stream);
    }
};

Engine::Engine(const std::filesystem::path& path) : parts_(std::make_unique<Parts>()) {
    Parts& p = *parts_;
    check(cudaSetDevice(0), "seçim");
    check(cudaStreamCreate(&p.stream), "akış");
    const std::vector<char> bytes = read_file(path);
    const std::size_t start = header_size(bytes);
    p.runtime.reset(need(nvinfer1::createInferRuntime(p.logger), "çalıştırıcı"));
    p.engine.reset(need(
        p.runtime->deserializeCudaEngine(bytes.data() + start, bytes.size() - start), "dosya"));
    p.context.reset(need(p.engine->createExecutionContext(), "bağlam"));
    if (p.engine->getNbIOTensors() != 2) throw std::runtime_error("Model tek giriş, tek çıkışlı değil.");

    for (int i = 0; i < 2; ++i) {
        const char* name = p.engine->getIOTensorName(i);
        const nvinfer1::Dims dims = p.engine->getTensorShape(name);
        if (p.engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
            throw std::runtime_error("Modelin girişi ve çıkışı 32 bitlik sayı olmalı.");
        }
        const bool input = p.engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
        Buffer& buffer = input ? p.in : p.out;
        if (input) {  // kare sayısı, renk, boy, en
            if (dims.nbDims != 4 || dims.d[0] != 1 || dims.d[1] != 3 || dims.d[2] < 1) {
                throw std::runtime_error("Modelin girişi 1 x 3 x boy x en değil.");
            }
            p.height = static_cast<int>(dims.d[2]);
            p.width = static_cast<int>(dims.d[3]);
            buffer.open(3ull * p.height * p.width);
        } else {  // kare sayısı, dört köşe sayısı ile güven, aday kutular
            if (dims.nbDims != 3 || dims.d[0] != 1 || dims.d[1] != 5 || dims.d[2] < 1) {
                throw std::runtime_error("Modelin çıkışı 1 x 5 x aday kutu değil.");
            }
            p.candidates = static_cast<std::size_t>(dims.d[2]);
            buffer.open(5 * p.candidates);
        }
        if (!p.context->setTensorAddress(name, buffer.device)) {
            throw std::runtime_error("Model belleğe bağlanamadı.");
        }
    }
}

Engine::~Engine() = default;

int Engine::width() const { return parts_->width; }
int Engine::height() const { return parts_->height; }
std::size_t Engine::candidates() const { return parts_->candidates; }
float* Engine::input() { return parts_->in.host; }

const float* Engine::run() {
    Parts& p = *parts_;
    check(cudaMemcpyAsync(p.in.device, p.in.host, p.in.bytes, cudaMemcpyHostToDevice, p.stream),
          "karenin kopyalanması");
    if (!p.context->enqueueV3(p.stream)) throw std::runtime_error("Model çalışmadı.");
    check(cudaMemcpyAsync(p.out.host, p.out.device, p.out.bytes, cudaMemcpyDeviceToHost, p.stream),
          "kutuların kopyalanması");
    check(cudaStreamSynchronize(p.stream), "bekleme");
    return p.out.host;
}
