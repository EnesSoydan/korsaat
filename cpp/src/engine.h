// TensorRT ile üretilmiş bir modeli yükler ve çalıştırır.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>

class Engine {
public:
    explicit Engine(const std::filesystem::path& path);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    int width() const;
    int height() const;
    std::size_t candidates() const;  // modelin her karede verdiği aday kutu sayısı

    float* input();      // 3 x height x width; run() çağrılmadan önce doldurulur
    const float* run();  // 5 x candidates; sonraki run() çağrısına kadar geçerli

private:
    struct Parts;
    std::unique_ptr<Parts> parts_;
};
