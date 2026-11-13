#include "video_classification/video.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace video_classification {
namespace {
struct AxisWeight {
    int index;
    std::int16_t weight;
};

struct AxisWeights {
    std::vector<std::vector<AxisWeight>> indices;
    int precision = 0;
};

AxisWeights antialias_weights(int source_size, int destination_size) {
    std::vector<std::vector<std::pair<int, double>>> floating(static_cast<std::size_t>(destination_size));
    const double scale = static_cast<double>(source_size) / destination_size;
    const double support = std::max(scale, 1.0);
    double max_weight = 0;
    for (int out = 0; out < destination_size; ++out) {
        const double center = (out + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - support + 0.5));
        const int last = std::min(source_size - 1, static_cast<int>(center + support + 0.5));
        auto& weights = floating[static_cast<std::size_t>(out)];
        double sum = 0;
        for (int in = first; in <= last; ++in) {
            const double distance = std::abs((in + 0.5 - center) / support);
            const double weight = std::max(0.0, 1.0 - distance);
            if (weight > 0) { weights.push_back({in, weight}); sum += weight; }
        }
        if (sum <= 0) throw std::runtime_error("Antialias resize produced an empty filter");
        for (auto& entry : weights) { entry.second /= sum; max_weight = std::max(max_weight, entry.second); }
    }
    int precision = 22;
    for (int p = 0; p < 22; ++p) {
        const auto next_max = static_cast<int>(0.5 + max_weight * static_cast<double>(1 << (p + 1)));
        if (next_max >= 32768) { precision = p; break; }
    }
    const int factor = 1 << precision;
    AxisWeights result;
    result.indices.resize(static_cast<std::size_t>(destination_size));
    result.precision = precision;
    for (int out = 0; out < destination_size; ++out) {
        auto& quantized = result.indices[static_cast<std::size_t>(out)];
        for (const auto& [index, weight] : floating[static_cast<std::size_t>(out)]) {
            const auto coefficient = static_cast<std::int16_t>(std::floor(weight * factor + 0.5));
            quantized.push_back({index, coefficient});
        }
    }
    return result;
}

cv::Mat resize_bilinear_antialias(const cv::Mat& source, cv::Size size) {
    const auto x_weights = antialias_weights(source.cols, size.width);
    const auto y_weights = antialias_weights(source.rows, size.height);
    cv::Mat horizontal(source.rows, size.width, CV_8UC3);
    for (int y = 0; y < source.rows; ++y) {
        for (int x = 0; x < size.width; ++x) {
            std::array<std::int64_t, 3> value{};
            for (const auto& weight : x_weights.indices[static_cast<std::size_t>(x)]) {
                const auto pixel = source.at<cv::Vec3b>(y, weight.index);
                for (int channel = 0; channel < 3; ++channel)
                    value[channel] += static_cast<std::int64_t>(pixel[channel]) * weight.weight;
            }
            auto& output = horizontal.at<cv::Vec3b>(y, x);
            for (int channel = 0; channel < 3; ++channel) {
                const auto rounded = (value[channel] + (std::int64_t{1} << (x_weights.precision - 1))) >> x_weights.precision;
                output[channel] = static_cast<std::uint8_t>(std::clamp<std::int64_t>(rounded, 0, 255));
            }
        }
    }
    cv::Mat output(size.height, size.width, CV_8UC3);
    for (int y = 0; y < size.height; ++y) {
        for (int x = 0; x < size.width; ++x) {
            std::array<std::int64_t, 3> value{};
            for (const auto& weight : y_weights.indices[static_cast<std::size_t>(y)]) {
                const auto pixel = horizontal.at<cv::Vec3b>(weight.index, x);
                for (int channel = 0; channel < 3; ++channel)
                    value[channel] += static_cast<std::int64_t>(pixel[channel]) * weight.weight;
            }
            auto& pixel = output.at<cv::Vec3b>(y, x);
            for (int channel = 0; channel < 3; ++channel) {
                const auto rounded = (value[channel] + (std::int64_t{1} << (y_weights.precision - 1))) >> y_weights.precision;
                pixel[channel] = static_cast<std::uint8_t>(std::clamp<std::int64_t>(rounded, 0, 255));
            }
        }
    }
    return output;
}

void validate(ClipShape s, const PreprocessConfig& c) {
    if (s.frames < 1 || s.frames > 1024 || s.height < 1 || s.width < 1 || s.height > 4096 || s.width > 4096)
        throw std::invalid_argument("Invalid clip dimensions");
    const auto elements = static_cast<std::uint64_t>(s.frames) * 3 * s.height * s.width;
    if (elements > 512ULL * 1024 * 1024) throw std::invalid_argument("Clip exceeds 2 GiB tensor limit");
    if (c.shortest_edge < 0 || c.shortest_edge > 8192 || (c.interpolation != cv::INTER_LINEAR && c.interpolation != cv::INTER_CUBIC))
        throw std::invalid_argument("Invalid resize configuration");
    if (c.antialias && c.interpolation != cv::INTER_LINEAR) throw std::invalid_argument("Antialias is supported only for bilinear resize");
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
    if (!f["antialias"].empty()) {
        if (!f["antialias"].isInt()) throw std::invalid_argument("antialias must be a boolean");
        int enabled = 0;
        f["antialias"] >> enabled;
        if (enabled != 0 && enabled != 1) throw std::invalid_argument("antialias must be boolean");
        c.antialias = enabled != 0;
    }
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
            const cv::Size resize_size(static_cast<int>(w), static_cast<int>(h));
        if (c.antialias)
                resized = resize_bilinear_antialias(frames[t], resize_size);
            else cv::resize(frames[t], resized, resize_size, 0, 0, c.interpolation);
            if (resized.rows < s.height || resized.cols < s.width) throw std::invalid_argument("Resize smaller than requested crop");
            resized = resized(cv::Rect((resized.cols - s.width) / 2, (resized.rows - s.height) / 2, s.width, s.height));
        } else if (c.antialias) resized = resize_bilinear_antialias(frames[t], cv::Size(s.width, s.height));
        else cv::resize(frames[t], resized, cv::Size(s.width, s.height), 0, 0, c.interpolation);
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
