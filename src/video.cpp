#include "video_classification/video.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace video_classification {
namespace {
void validate(ClipShape s, const PreprocessConfig& c) {
    if (s.frames < 1 || s.frames > 1024 || s.height < 1 || s.width < 1 || s.height > 4096 || s.width > 4096)
        throw std::invalid_argument("Invalid clip dimensions");
    const auto elements = static_cast<std::uint64_t>(s.frames) * 3 * s.height * s.width;
    if (elements > 512ULL * 1024 * 1024) throw std::invalid_argument("Clip exceeds 2 GiB tensor limit");
    if (c.shortest_edge < 0 || c.shortest_edge > 8192 || (c.interpolation != cv::INTER_LINEAR && c.interpolation != cv::INTER_CUBIC))
        throw std::invalid_argument("Invalid resize configuration");
    if (!std::isfinite(c.rescale) || !std::isfinite(c.offset)) throw std::invalid_argument("Invalid rescale or offset");
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(c.mean[i]) || !std::isfinite(c.std[i]) || c.std[i] <= 0) throw std::invalid_argument("Invalid normalization");
}
}
Layout parse_layout(const std::string& name) {
    if (name == "NTCHW") return Layout::NTCHW;
    if (name == "NCTHW") return Layout::NCTHW;
    if (name == "NTHWC") return Layout::NTHWC;
    throw std::invalid_argument("Layout must be NTCHW, NCTHW or NTHWC");
}
ClipShape clip_shape(const std::vector<std::int64_t>& shape, Layout layout) {
    if (shape.size() != 5 || shape[0] != 1) throw std::invalid_argument("Expected rank-5 input with batch one");
    for (auto d : shape) if (d <= 0 || d > 4096) throw std::invalid_argument("Clip dimensions must be fixed and positive");
    const int channel = layout == Layout::NTCHW ? 2 : layout == Layout::NCTHW ? 1 : 4;
    if (shape[channel] != 3) throw std::invalid_argument("Layout channel axis must have size three");
    ClipShape s{static_cast<int>(shape[layout == Layout::NCTHW ? 2 : 1]),
                static_cast<int>(shape[layout == Layout::NTHWC ? 2 : 3]),
                static_cast<int>(shape[layout == Layout::NTHWC ? 3 : 4]), layout};
    validate(s, {});
    return s;
}
PreprocessConfig family_config(const std::string& family, int crop_height) {
    PreprocessConfig c;
    if (family == "videomae") return c;
    if (family == "vivit") {
        c.shortest_edge = 256; c.rescale = 1.0F / 127.5F; c.offset = -1;
    } else if (family == "timesformer") {
        c.shortest_edge = 224; c.mean = {0.45F, 0.45F, 0.45F}; c.std = {0.225F, 0.225F, 0.225F};
    } else if (family == "pe_video") {
        c.mean = {0.5F, 0.5F, 0.5F}; c.std = {0.5F, 0.5F, 0.5F};
    } else if (family == "vjepa2") {
        if (crop_height < 1 || crop_height > 4096) throw std::invalid_argument("Invalid crop height");
        c.shortest_edge = crop_height * 256 / 224;
    } else if (family == "videoprism") {
        c.interpolation = cv::INTER_CUBIC; c.mean = {0, 0, 0}; c.std = {1, 1, 1};
    } else throw std::invalid_argument("Unknown family: " + family);
    return c;
}
PreprocessConfig load_preprocess_config(const std::string& path, PreprocessConfig c) {
    cv::FileStorage f(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!f.isOpened()) throw std::runtime_error("Cannot open preprocessing config: " + path);
    for (auto key : {"shortest_edge", "interpolation", "rescale", "offset", "mean", "std"})
        if (f[key].empty()) throw std::invalid_argument(std::string("Missing preprocessing field: ") + key);
    f["shortest_edge"] >> c.shortest_edge;
    f["interpolation"] >> c.interpolation;
    f["rescale"] >> c.rescale;
    f["offset"] >> c.offset;
    if (f["mean"].size() != 3 || f["std"].size() != 3) throw std::invalid_argument("mean/std must have three channels");
    for (int i = 0; i < 3; ++i) { f["mean"][i] >> c.mean[i]; f["std"][i] >> c.std[i]; }
    validate({1, 1, 1, Layout::NTCHW}, c);
    return c;
}
std::vector<std::size_t> sample_indices(std::size_t count, std::size_t frames) {
    if (!count || !frames) throw std::invalid_argument("Cannot sample empty clip");
    std::vector<std::size_t> indices(frames);
    for (std::size_t i = 0; i < frames; ++i)
        indices[i] = frames == 1 ? 0 : static_cast<std::size_t>(std::floor(static_cast<long double>(i) * (count - 1) / (frames - 1) + 0.5L));
    return indices;
}
std::vector<cv::Mat> read_clip(const std::string& path, int frames) {
    if (frames < 1 || frames > 1024) throw std::invalid_argument("Invalid requested frame count");
    cv::VideoCapture reader(path);
    if (!reader.isOpened()) throw std::runtime_error("Cannot open video: " + path);
    // Count actually decodable frames, avoiding unreliable container frame counts.
    // Two sequential passes retain only the sampled frames, with no random seeks.
    cv::Mat frame;
    std::size_t count = 0;
    while (reader.read(frame)) ++count;
    auto indices = sample_indices(count, static_cast<std::size_t>(frames));
    reader.release();
    if (!reader.open(path)) throw std::runtime_error("Cannot reopen video: " + path);
    std::vector<cv::Mat> selected;
    std::size_t position = 0, next = 0;
    while (next < indices.size() && reader.read(frame)) {
        while (next < indices.size() && indices[next] == position) {
            selected.push_back(frame.clone()); ++next;
        }
        ++position;
    }
    if (selected.size() != indices.size()) throw std::runtime_error("Video changed or decode failed during sampling");
    return selected;
}
std::vector<float> preprocess(const std::vector<cv::Mat>& frames, ClipShape s, const PreprocessConfig& c) {
    validate(s, c);
    if (frames.size() != static_cast<std::size_t>(s.frames)) throw std::invalid_argument("Incorrect sampled frame count");
    const auto plane = static_cast<std::size_t>(s.height) * s.width;
    std::vector<float> data(frames.size() * 3 * plane);
    for (std::size_t t = 0; t < frames.size(); ++t) {
        if (frames[t].empty() || frames[t].type() != CV_8UC3) throw std::invalid_argument("Expected BGR uint8 frame");
        cv::Mat resized, rgb;
        if (c.shortest_edge) {
            const double scale = static_cast<double>(c.shortest_edge) / std::min(frames[t].rows, frames[t].cols);
            const double h = frames[t].rows * scale, w = frames[t].cols * scale;
            if (h > 32768 || w > 32768 || h * w > 67108864) throw std::invalid_argument("Resized frame too large");
            cv::resize(frames[t], resized, cv::Size(static_cast<int>(w), static_cast<int>(h)), 0, 0, c.interpolation);
            if (resized.rows < s.height || resized.cols < s.width) throw std::invalid_argument("Resize smaller than requested crop");
            resized = resized(cv::Rect((resized.cols - s.width) / 2, (resized.rows - s.height) / 2, s.width, s.height));
        } else cv::resize(frames[t], resized, cv::Size(s.width, s.height), 0, 0, c.interpolation);
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        for (int y = 0; y < s.height; ++y) for (int x = 0; x < s.width; ++x) for (std::size_t ch = 0; ch < 3; ++ch) {
            const auto pixel = static_cast<std::size_t>(y) * s.width + x;
            const auto index = s.layout == Layout::NTCHW ? (t * 3 + ch) * plane + pixel :
                               s.layout == Layout::NCTHW ? (ch * frames.size() + t) * plane + pixel :
                               (t * plane + pixel) * 3 + ch;
            data[index] = (rgb.at<cv::Vec3b>(y, x)[static_cast<int>(ch)] * c.rescale + c.offset - c.mean[ch]) / c.std[ch];
        }
    }
    return data;
}
}
