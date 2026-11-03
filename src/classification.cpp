#include "video_classification/classification.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
namespace video_classification {
std::vector<Prediction> top_k(const std::vector<float>& logits, std::size_t k) {
    if (logits.empty() || k == 0) throw std::invalid_argument("Empty logits or zero top-k");
    for (float x : logits) if (!std::isfinite(x)) throw std::runtime_error("Nonfinite logits");
    double sum = 0;
    const float maximum = *std::max_element(logits.begin(), logits.end());
    for (float x : logits) sum += std::exp(static_cast<double>(x) - maximum);
    std::vector<Prediction> result;
    for (std::size_t i = 0; i < logits.size(); ++i)
        result.push_back({i, static_cast<float>(std::exp(static_cast<double>(logits[i]) - maximum) / sum)});
    const auto n = std::min(k, result.size());
    std::partial_sort(result.begin(), result.begin() + n, result.end(), [](auto a, auto b) {
        return a.probability == b.probability ? a.index < b.index : a.probability > b.probability;
    });
    result.resize(n);
    return result;
}
std::vector<std::string> read_labels(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot read labels: " + path);
    std::vector<std::string> labels;
    for (std::string line; std::getline(input, line);) {
        if (!line.empty() && line.back() == 13) line.pop_back();
        if (line.empty()) throw std::runtime_error("Empty label");
        labels.push_back(line);
    }
    if (labels.empty()) throw std::runtime_error("No labels");
    return labels;
}
std::vector<float> read_tensor(const std::string& path, std::size_t elements) {
    if (!elements || elements > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float))
        throw std::runtime_error("Invalid tensor size");
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto bytes = elements * sizeof(float);
    if (!input || input.tellg() != static_cast<std::streamoff>(bytes)) throw std::runtime_error("Tensor byte count mismatch");
    input.seekg(0);
    std::vector<float> data(elements);
    if (!input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes))) throw std::runtime_error("Cannot read tensor");
    for (float x : data) if (!std::isfinite(x)) throw std::runtime_error("Nonfinite input");
    return data;
}
}
