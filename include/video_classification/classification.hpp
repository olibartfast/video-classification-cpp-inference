#pragma once
#include <cstddef>
#include <string>
#include <vector>
namespace video_classification {
struct Prediction { std::size_t index; float probability; };
std::vector<Prediction> top_k(const std::vector<float>& logits, std::size_t k);
std::vector<std::string> read_labels(const std::string& path);
std::vector<float> read_tensor(const std::string& path, std::size_t elements);
}
