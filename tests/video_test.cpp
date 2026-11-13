#include "video_classification/video.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace video_classification;
void require(bool value, const char* text) { if (!value) throw std::runtime_error(text); }
int main() {
    try {
        require(sample_indices(2, 4) == std::vector<std::size_t>{0, 0, 1, 1}, "short clip repetition");
        require(sample_indices(5, 3) == std::vector<std::size_t>{0, 2, 4}, "uniform sampling");
        int rejected = 0;
        try { (void)sample_indices(0, 4); } catch (const std::exception&) { ++rejected; }
        try { (void)clip_shape({1, 2, 3, 4, 4}, Layout::NCTHW); } catch (const std::exception&) { ++rejected; }
        try { (void)family_config("unknown", 224); } catch (const std::exception&) { ++rejected; }
        require(rejected == 3, "invalid contract rejection");
        std::vector<cv::Mat> frames{cv::Mat(2, 4, CV_8UC3, cv::Scalar(0, 0, 255)), cv::Mat(2, 4, CV_8UC3, cv::Scalar(255, 0, 0))};
        auto config = family_config("videoprism", 2);
        for (auto layout : {Layout::NTCHW, Layout::NCTHW, Layout::NTHWC}) {
            auto data = preprocess(frames, {2, 2, 2, layout}, config);
            require(data.size() == 24 && std::abs(data[0] - 1) < 1e-6F, "RGB packing");
            const auto blue = layout == Layout::NTCHW ? 20U : layout == Layout::NCTHW ? 20U : 14U;
            require(std::abs(data[blue] - 1) < 1e-6F, "temporal/channel layout");
        }
        for (auto family : {"videomae", "vivit", "timesformer", "pe_video", "vjepa2", "videoprism"}) {
            auto c = family_config(family, 2);
            auto data = preprocess({frames[0]}, {1, 2, 2, Layout::NTCHW}, c);
            const float expected = (255 * c.rescale + c.offset - c.mean[0]) / c.std[0];
            require(std::abs(data[0] - expected) < 1e-5F, "family normalization");
        }
        cv::Mat gradient(2, 4, CV_8UC3);
        for (int y = 0; y < 2; ++y) for (int x = 0; x < 4; ++x) gradient.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, static_cast<unsigned char>(x * 50));
        config.shortest_edge = 2;
        auto crop = preprocess({gradient}, {1, 2, 2, Layout::NTCHW}, config);
        require(std::abs(crop[0] - 50.0F / 255) < 1e-5F && std::abs(crop[1] - 100.0F / 255) < 1e-5F, "center crop");
        cv::Mat downsample(4, 8, CV_8UC3, cv::Scalar(0, 0, 0));
        const unsigned char red[] = {0, 0, 0, 100, 100, 100, 200, 200};
        for (int y = 0; y < downsample.rows; ++y)
            for (int x = 0; x < downsample.cols; ++x) downsample.at<cv::Vec3b>(y, x)[2] = red[x];
        PreprocessConfig antialias;
        antialias.shortest_edge = 2;
        antialias.antialias = true;
        antialias.mean = {0, 0, 0};
        antialias.std = {1, 1, 1};
        const auto antialiased = preprocess({downsample}, {1, 2, 2, Layout::NTCHW}, antialias);
        require(std::abs(antialiased[0] - 50.0F / 255.0F) < 1e-5F &&
                std::abs(antialiased[1] - 113.0F / 255.0F) < 1e-5F,
                "antialiased half-pixel resize with centered crop and RGB order");
        cv::Mat checker(2, 2, CV_8UC3);
        const unsigned char pattern[2][2] = {{0, 255}, {255, 0}};
        for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x)
            checker.at<cv::Vec3b>(y, x) = cv::Vec3b(pattern[y][x], pattern[y][x], pattern[y][x]);
        auto enlargement_config = antialias;
        enlargement_config.shortest_edge = 0;
        const auto enlarged = preprocess({checker}, {1, 4, 4, Layout::NTCHW}, enlargement_config);
        const unsigned char expected_enlarged[4][4] = {
            {0, 64, 191, 255}, {64, 96, 159, 191},
            {191, 159, 96, 64}, {255, 191, 64, 0},
        };
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x)
            require(std::abs(enlarged[static_cast<std::size_t>(y) * 4 + x] - expected_enlarged[y][x] / 255.0F) < 1e-5F,
                    "antialiased bilinear enlargement fixture");
        auto unsupported = antialias;
        unsupported.interpolation = cv::INTER_CUBIC;
        try { (void)preprocess({checker}, {1, 4, 4, Layout::NTCHW}, unsupported); } catch (const std::exception&) { ++rejected; }
        const auto config_path = std::filesystem::temp_directory_path() / "video-classification-antialias-test.json";
        {
            std::ofstream config_file(config_path);
            config_file << R"({"shortest_edge":2,"interpolation":1,"antialias":true,"rescale":0.0039215686,"offset":0,"mean":[0,0,0],"std":[1,1,1]})";
        }
        require(load_preprocess_config(config_path.string(), PreprocessConfig{}).antialias, "boolean antialias config not loaded");
        {
            std::ofstream config_file(config_path);
            config_file << R"({"shortest_edge":2,"interpolation":1,"antialias":0.5,"rescale":0.0039215686,"offset":0,"mean":[0,0,0],"std":[1,1,1]})";
        }
        try { (void)load_preprocess_config(config_path.string(), PreprocessConfig{}); } catch (const std::exception&) { ++rejected; }
        std::filesystem::remove(config_path);
        config.std[0] = 0;
        try { (void)preprocess({frames[0]}, {1, 2, 2, Layout::NTCHW}, config); } catch (const std::exception&) { ++rejected; }
        require(rejected == 6, "invalid preprocessing config accepted");
        const auto path = std::filesystem::temp_directory_path() / "video-classification-test.avi";
        {
            cv::VideoWriter writer(path.string(), cv::VideoWriter::fourcc(77, 74, 80, 71), 10, cv::Size(16, 16));
            require(writer.isOpened(), "MJPEG writer unavailable");
            writer.write(cv::Mat(16, 16, CV_8UC3, cv::Scalar(0, 0, 255)));
            writer.write(cv::Mat(16, 16, CV_8UC3, cv::Scalar(255, 0, 0)));
        }
        auto decoded = read_clip(path.string(), 4);
        std::filesystem::remove(path);
        require(decoded.size() == 4 && decoded[0].at<cv::Vec3b>(0, 0)[2] > 240 &&
                decoded[3].at<cv::Vec3b>(0, 0)[0] > 240, "video decode and repeat");
        std::cout << "video tests passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
}
