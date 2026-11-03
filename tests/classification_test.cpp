#include "video_classification/classification.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
int main() {
    try {
        auto p = video_classification::top_k({10000, 10000, 9999}, 9);
        if (p.size() != 3 || p[0].index != 0 || p[1].index != 1) throw std::runtime_error("ranking/ties");
        float sum = 0;
        for (auto x : p) sum += x.probability;
        if (std::abs(sum - 1) > 1e-6F) throw std::runtime_error("softmax stability");
        int rejected = 0;
        for (auto values : {std::vector<float>{}, std::vector<float>{std::numeric_limits<float>::infinity()}}) {
            try { (void)video_classification::top_k(values, 5); } catch (const std::exception&) { ++rejected; }
        }
        if (rejected != 2) throw std::runtime_error("invalid logits accepted");
        try { (void)video_classification::read_tensor("no-such-tensor", 3); } catch (const std::exception&) { ++rejected; }
        if (rejected != 3) throw std::runtime_error("missing tensor accepted");
        std::cout << "classification tests passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
}
