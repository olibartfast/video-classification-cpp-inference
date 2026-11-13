#include "video_classification/video.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    using namespace video_classification;
    try {
        if (argc != 3) throw std::invalid_argument("Usage: videomae_video_probe VIDEO OUTPUT_DIR");
        const std::string video_path = argv[1];
        const std::string output_dir = argv[2];
        constexpr int frames = 16, side = 224;
        cv::VideoCapture capture(video_path);
        if (!capture.isOpened()) throw std::runtime_error("Cannot open video");
        cv::Mat frame;
        std::size_t count = 0;
        while (capture.read(frame)) ++count;
        const auto indices = sample_indices(count, frames);
        const auto selected = read_clip(video_path, frames);
        if (selected.size() != indices.size()) throw std::runtime_error("Selected frame count mismatch");
        // Independently make one sequential pass and select the expected
        // half-up indices; compare decoded pixels with read_clip's result.
        if (!capture.open(video_path)) throw std::runtime_error("Cannot reopen video for frame-index verification");
        std::size_t position = 0, next = 0;
        while (next < indices.size() && capture.read(frame)) {
            while (next < indices.size() && indices[next] == position) {
                if (cv::norm(frame, selected[next], cv::NORM_INF) != 0.0)
                    throw std::runtime_error("read_clip frame does not match independent sequential index selection");
                ++next;
            }
            ++position;
        }
        if (next != indices.size()) throw std::runtime_error("Independent frame-index selection did not reach all samples");
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto path = output_dir + "/frame-" + std::to_string(i) + ".png";
            if (!cv::imwrite(path, selected[i])) throw std::runtime_error("Cannot write selected frame: " + path);
        }
        PreprocessConfig config;
        config.shortest_edge = side;
        config.interpolation = cv::INTER_LINEAR;
        config.antialias = true;
        const ClipShape shape{frames, side, side, Layout::NTCHW};
        const auto tensor = preprocess(selected, shape, config);
        std::ofstream raw(output_dir + "/native-preprocessed.f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(tensor.data()), static_cast<std::streamsize>(tensor.size() * sizeof(float)));
        if (!raw) throw std::runtime_error("Cannot write native tensor");
        std::ofstream json(output_dir + "/native-video.json");
        json << "{\n  \"decoded_frame_count\": " << count << ",\n  \"frame_indices\": [";
        for (std::size_t i = 0; i < indices.size(); ++i) json << (i ? ", " : "") << indices[i];
        json << "],\n  \"layout\": \"NTCHW\",\n  \"shape\": [1, 16, 3, 224, 224],\n"
             "  \"resize\": \"bilinear antialias shortest-edge 224, centered crop 224x224\",\n"
             "  \"color_order\": \"BGR input converted to RGB\",\n"
             "  \"independent_sequential_frame_check\": true\n}\n";
        if (!json) throw std::runtime_error("Cannot write probe metadata");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "videomae_video_probe: " << error.what() << '\n';
        return 1;
    }
}
