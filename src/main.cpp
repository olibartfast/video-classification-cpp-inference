#include "video_classification/classification.hpp"
#include "video_classification/inference.hpp"
#include "video_classification/video.hpp"
#include <bit>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
namespace {
constexpr const char* usage =
    "Usage: inference_app model.onnx video.mp4 labels.txt --family NAME [options]\n"
    "Families: videomae vivit timesformer pe_video vjepa2 videoprism\n"
    "Options:\n"
    "  --layout NTCHW|NCTHW|NTHWC   default NTCHW\n"
    "  --config preprocessing.json override family preprocessing\n"
    "  --frames N                  required for a dynamic temporal axis\n"
    "  --top-k N                   default 5\n"
    "  --repeat N                  timed inference repetitions (default 1)\n"
    "  --tensor                    input is little-endian float32, already preprocessed\n";
int positive(const std::string& value, int maximum) {
    std::size_t used = 0;
    int n = std::stoi(value, &used);
    if (used != value.size() || n < 1 || n > maximum) throw std::invalid_argument("Invalid positive integer: " + value);
    return n;
}
}
int main(int argc, char** argv) {
    using namespace video_classification;
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") { std::cout << usage; return 0; }
        if (argc < 4) throw std::invalid_argument(usage);
        std::string family, config_path, layout_name = "NTCHW";
        int repeats = 1, frames = 0, k = 5;
        bool tensor_input = false;
        for (int i = 4; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--tensor") { tensor_input = true; continue; }
            if (i + 1 == argc) throw std::invalid_argument("Missing value for " + option);
            const std::string value = argv[++i];
            if (option == "--family") family = value;
            else if (option == "--layout") layout_name = value;
            else if (option == "--config") config_path = value;
            else if (option == "--frames") frames = positive(value, 1024);
            else if (option == "--top-k") k = positive(value, 100000);
            else if (option == "--repeat") repeats = positive(value, 10000);
            else throw std::invalid_argument("Unknown option: " + option);
        }
        if (!tensor_input && family.empty()) throw std::invalid_argument("--family is required for video input");
        const auto layout = parse_layout(layout_name);
        const auto labels = read_labels(argv[3]);
        Classifier classifier(argv[1]);
        auto shape = classifier.input_shape();
        if (shape[0] < 0) shape[0] = 1;
        const auto temporal = layout == Layout::NCTHW ? 2U : 1U;
        if (shape[temporal] < 0) {
            if (!frames) throw std::invalid_argument("--frames required for dynamic temporal axis");
            shape[temporal] = frames;
        } else if (frames && shape[temporal] != frames) throw std::invalid_argument("--frames conflicts with fixed model shape");
        const auto clip = clip_shape(shape, layout);
        const auto start_prepare = std::chrono::steady_clock::now();
        std::vector<float> data;
        if (tensor_input) {
            if constexpr (std::endian::native != std::endian::little) throw std::runtime_error("Only little-endian tensor input supported");
            data = read_tensor(argv[2], static_cast<std::size_t>(clip.frames) * 3 * clip.height * clip.width);
        } else {
            auto config = family_config(family, clip.height);
            if (!config_path.empty()) config = load_preprocess_config(config_path, config);
            data = preprocess(read_clip(argv[2], clip.frames), clip, config);
        }
        const auto prepared = std::chrono::steady_clock::now();
        auto logits = classifier.infer(data, shape);
        if (logits.size() != labels.size()) throw std::runtime_error("Labels count differs from model class count");
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) logits = classifier.infer(data, shape);
        const auto end = std::chrono::steady_clock::now();
        for (auto p : top_k(logits, static_cast<std::size_t>(k)))
            std::cout << p.index << "\t" << labels[p.index] << "\t" << p.probability << "\n";
        std::cerr << "frames=" << clip.frames << " size=" << clip.width << "x" << clip.height << " layout=" << layout_name
                  << " prepare_ms=" << std::chrono::duration<double, std::milli>(prepared - start_prepare).count()
                  << " cpu_inference_mean_ms=" << std::chrono::duration<double, std::milli>(end - start).count() / repeats
                  << " repeats=" << repeats << " (one warmup; model load excluded)\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << "\n"; return 1; }
}
