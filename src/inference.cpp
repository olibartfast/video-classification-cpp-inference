#include "video_classification/inference.hpp"
#include <onnxruntime_cxx_api.h>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace video_classification {
struct Classifier::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "video-classification"};
    Ort::SessionOptions options;
    Ort::Session session{nullptr};
    std::vector<std::int64_t> shape;
    std::string input_name, output_name;
    explicit Impl(const std::string& path) {
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, path.c_str(), options);
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
            throw std::runtime_error("Expected single-input model with one logits output; export auxiliary inputs into the graph");
        auto type = session.GetInputTypeInfo(0);
        auto tensor = type.GetTensorTypeAndShapeInfo();
        if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("Expected float32 clip input");
        shape = tensor.GetShape();
        if (shape.size() != 5) throw std::runtime_error("Expected rank-5 clip input");
        Ort::AllocatorWithDefaultOptions allocator;
        input_name = session.GetInputNameAllocated(0, allocator).get();
        output_name = session.GetOutputNameAllocated(0, allocator).get();
        auto output_type = session.GetOutputTypeInfo(0);
        auto output = output_type.GetTensorTypeAndShapeInfo();
        const auto output_shape = output.GetShape();
        if (output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || output_shape.size() != 2)
            throw std::runtime_error("Expected float32 classifier logits [batch,classes]; encoder tokens need a trained head");
    }
};
Classifier::Classifier(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
Classifier::~Classifier() = default;
Classifier::Classifier(Classifier&&) noexcept = default;
Classifier& Classifier::operator=(Classifier&&) noexcept = default;
const std::vector<std::int64_t>& Classifier::input_shape() const { return impl_->shape; }
std::vector<float> Classifier::infer(std::vector<float>& input, const std::vector<std::int64_t>& shape) {
    if (shape.size() != impl_->shape.size() || shape[0] != 1) throw std::invalid_argument("Expected batch-one rank-5 shape");
    std::size_t count = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        const auto dim = shape[i];
        if (dim <= 0 || (impl_->shape[i] > 0 && impl_->shape[i] != dim) ||
            static_cast<std::uint64_t>(dim) > std::numeric_limits<std::size_t>::max() / count)
            throw std::invalid_argument("Input shape violates model contract");
        count *= static_cast<std::size_t>(dim);
    }
    if (count != input.size()) throw std::invalid_argument("Input element count mismatch");
    for (float value : input) if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite input");
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape.data(), shape.size());
    const char* inputs[] = {impl_->input_name.c_str()};
    const char* outputs[] = {impl_->output_name.c_str()};
    auto result = impl_->session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
    if (!result[0].IsTensor()) throw std::runtime_error("Expected logits tensor");
    auto info = result[0].GetTensorTypeAndShapeInfo();
    const auto output_shape = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || output_shape.size() != 2 || output_shape[0] != 1 || output_shape[1] <= 0)
        throw std::runtime_error("Expected float32 logits [1,classes]");
    const auto* data = result[0].GetTensorData<float>();
    return {data, data + info.GetElementCount()};
}
}
