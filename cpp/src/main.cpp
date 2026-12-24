// Kareleri sırayla okur, insanları bulur, kutuları bir tabloya yazar. Python gerekmez.
//
//   korsaat <model.engine> <kareler.txt> <kutular.csv> [süreler.csv] [saniyede kare]
//
// Son sayı verilirse kareler kameradan gelir gibi o aralıkla işlenir; verilmezse art arda.

#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "boxes.h"
#include "engine.h"
#include "image.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kWarmUp = 50;  // ilk çalıştırmalar yavaştır; ölçüme girmesin diye önce boş kare

std::vector<fs::path> read_list(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Kare listesi açılamadı.");
    std::vector<fs::path> names;
    for (std::string line; std::getline(file, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) names.emplace_back(std::u8string(line.begin(), line.end()));
    }
    return names;
}

std::ofstream open_table(const fs::path& path, const char* header) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Tablo yazılamıyor.");
    file << header << '\n';
    return file;
}

double milliseconds(Clock::duration time) {
    return std::chrono::duration<double, std::milli>(time).count();
}

void run(const std::vector<fs::path>& arguments, double rate) {
    Engine engine(arguments[0]);
    const ImageReader reader;
    const std::vector<fs::path> frames = read_list(arguments[1]);
    std::ofstream table = open_table(arguments[2], "frame,x1,y1,x2,y2,score");
    std::vector<std::array<Clock::time_point, 5>> times;
    times.reserve(frames.size());

    std::fill_n(engine.input(), 3ull * engine.width() * engine.height(), 0.5f);
    for (int i = 0; i < kWarmUp; ++i) engine.run();

    const Clock::time_point start = Clock::now();
    for (std::size_t i = 0; i < frames.size(); ++i) {
        if (rate > 0) {
            const std::chrono::duration<double> wait(static_cast<double>(i) / rate);
            std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(wait));
        }
        const auto begin = Clock::now();
        const Image image = reader.read(frames[i]);
        if (image.width * engine.height() != image.height * engine.width()) {
            throw std::runtime_error("Karenin en-boy oranı modelinkinden farklı.");
        }
        const auto read = Clock::now();
        prepare(image, engine.width(), engine.height(), engine.input());
        const auto prepared = Clock::now();
        const float* raw = engine.run();
        const auto looked = Clock::now();
        const float scale = static_cast<float>(engine.width()) / static_cast<float>(image.width);
        for (const Box& box :
             read_boxes(raw, engine.candidates(), {}, scale, static_cast<float>(image.width),
                        static_cast<float>(image.height))) {
            table << std::format("{},{:.4f},{:.4f},{:.4f},{:.4f},{:.6f}\n", i, box.x1, box.y1, box.x2,
                                 box.y2, box.score);
        }
        table.flush();
        times.push_back({begin, read, prepared, looked, Clock::now()});
    }
    if (!table) throw std::runtime_error("Kutular yazılamadı.");

    if (arguments.size() > 3) {
        std::ofstream file = open_table(arguments[3], "read,prepare,model,boxes,total");
        for (const auto& t : times) {
            for (std::size_t step = 1; step < t.size(); ++step) {
                file << std::format("{:.4f},", milliseconds(t[step] - t[step - 1]));
            }
            file << std::format("{:.4f}\n", milliseconds(t.back() - t.front()));
        }
    }
    std::cout << frames.size() << " kare\n";
}

}  // namespace

int wmain(int count, wchar_t** values) {
    SetConsoleOutputCP(CP_UTF8);
    if (count < 4 || count > 6) {
        std::cerr << "korsaat <model.engine> <kareler.txt> <kutular.csv> [süreler.csv] [saniyede "
                     "kare]\n";
        return 2;
    }
    try {
        const double rate = count > 5 ? std::stod(values[5]) : 0;
        run({values + 1, values + std::min(count, 5)}, rate);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
