#pragma once
#include <opencv2/core.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace video_classification {
enum class Layout { NTCHW, NCTHW, NTHWC };
struct ClipShape {
    int frames, height, width;
    Layout layout;
};
struct PreprocessConfig {
    int shortest_edge = 0;
    int interpolation = 1;
    bool antialias = false;
    float rescale = 1.0F / 255.0F;
    float offset = 0;
    std::array<float, 3> mean{0.485F, 0.456F, 0.406F};
    std::array<float, 3> std{0.229F, 0.224F, 0.225F};
};
Layout parse_layout(const std::string& name);
ClipShape clip_shape(const std::vector<std::int64_t>& shape, Layout layout);
PreprocessConfig family_config(const std::string& family, int crop_height);
PreprocessConfig load_preprocess_config(const std::string& path, PreprocessConfig defaults);
std::vector<std::size_t> sample_indices(std::size_t count, std::size_t frames);
std::vector<cv::Mat> read_clip(const std::string& path, int frames);
std::vector<float> preprocess(const std::vector<cv::Mat>& frames, ClipShape shape, const PreprocessConfig& config);
}
