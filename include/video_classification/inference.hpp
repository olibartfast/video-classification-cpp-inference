#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace video_classification {
class Classifier {
  public:
    explicit Classifier(const std::string& model_path);
    ~Classifier();
    Classifier(Classifier&&) noexcept;
    Classifier& operator=(Classifier&&) noexcept;
    Classifier(const Classifier&) = delete;
    Classifier& operator=(const Classifier&) = delete;
    const std::vector<std::int64_t>& input_shape() const;
    std::vector<float> infer(std::vector<float>& input, const std::vector<std::int64_t>& shape);
  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
