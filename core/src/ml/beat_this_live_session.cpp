#include "ml/beat_this_live_session.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <numeric>
#include <vector>

namespace tiktak::ml {

struct BeatThisLiveSession::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "tiktak-live"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::vector<std::vector<std::int64_t>> state_shapes;
    std::array<std::vector<std::vector<float>>, 2> state;   // [current, next]
    int current = 0;
};

BeatThisLiveSession::BeatThisLiveSession() : impl_(std::make_unique<Impl>()) {
    impl_->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    impl_->options.SetIntraOpNumThreads(1);
    impl_->options.SetInterOpNumThreads(1);
    impl_->options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
}

BeatThisLiveSession::~BeatThisLiveSession() = default;

bool BeatThisLiveSession::isOpen() const { return impl_ && impl_->session != nullptr; }

std::size_t BeatThisLiveSession::stateFloats() const {
    std::size_t total = 0;
    for (const auto& tensor : impl_->state[0]) total += tensor.size();
    return total;
}

bool BeatThisLiveSession::open(const std::string& model_path) {
    reason_.clear();
    impl_->session.reset();
    impl_->input_names.clear();
    impl_->output_names.clear();
    impl_->state_shapes.clear();
    try {
        const std::filesystem::path native_path(model_path);
        impl_->session =
            std::make_unique<Ort::Session>(impl_->env, native_path.c_str(), impl_->options);
        Ort::AllocatorWithDefaultOptions allocator;
        const std::size_t inputs = impl_->session->GetInputCount();
        const std::size_t outputs = impl_->session->GetOutputCount();
        for (std::size_t i = 0; i < inputs; ++i) {
            impl_->input_names.emplace_back(
                impl_->session->GetInputNameAllocated(i, allocator).get());
        }
        for (std::size_t i = 0; i < outputs; ++i) {
            impl_->output_names.emplace_back(
                impl_->session->GetOutputNameAllocated(i, allocator).get());
        }
        // The contract export_beat_this_live.py writes, checked rather than
        // trusted: a graph that is not the step would otherwise run and return
        // numbers.
        if (inputs < 3 || inputs != outputs || impl_->input_names[0] != "spect" ||
            impl_->input_names[1] != "position" || impl_->output_names[0] != "beat" ||
            impl_->output_names[1] != "downbeat") {
            reason_ = model_path + " is not a Beat This! Live step graph";
            impl_->session.reset();
            return false;
        }
        for (std::size_t i = 2; i < inputs; ++i) {
            const std::string& in = impl_->input_names[i];
            const std::string& out = impl_->output_names[i];
            if (in.rfind("in_", 0) != 0 || out != "out_" + in.substr(3)) {
                reason_ = "state input " + in + " has no matching output";
                impl_->session.reset();
                return false;
            }
            auto shape = impl_->session->GetInputTypeInfo(i)
                             .GetTensorTypeAndShapeInfo()
                             .GetShape();
            if (std::any_of(shape.begin(), shape.end(), [](std::int64_t d) { return d <= 0; })) {
                reason_ = "state " + in + " has a dynamic shape";
                impl_->session.reset();
                return false;
            }
            impl_->state_shapes.push_back(shape);
        }
    } catch (const Ort::Exception& error) {
        reason_ = std::string("could not open ") + model_path + ": " + error.what();
        impl_->session.reset();
        return false;
    }
    for (auto& set : impl_->state) {
        set.clear();
        for (const auto& shape : impl_->state_shapes) {
            const auto count = std::accumulate(shape.begin(), shape.end(), std::int64_t{1},
                                               std::multiplies<std::int64_t>());
            set.emplace_back(static_cast<std::size_t>(count), 0.0f);
        }
    }
    impl_->current = 0;
    return true;
}

bool BeatThisLiveSession::step(const float* spectrogram, std::size_t frames, std::size_t mels,
                               std::int64_t position, float* beat_logits,
                               float* downbeat_logits) {
    if (!isOpen() || spectrogram == nullptr || frames == 0 || mels == 0 ||
        beat_logits == nullptr || downbeat_logits == nullptr || position < 0) {
        return false;
    }
    Impl& m = *impl_;
    auto& now = m.state[static_cast<std::size_t>(m.current)];
    auto& next = m.state[static_cast<std::size_t>(1 - m.current)];
    if (position == 0) {
        for (auto& tensor : now) std::fill(tensor.begin(), tensor.end(), 0.0f);
    }
    try {
        Ort::IoBinding binding(*m.session);
        const std::array<std::int64_t, 3> spect_shape{1, static_cast<std::int64_t>(frames),
                                                      static_cast<std::int64_t>(mels)};
        const std::array<std::int64_t, 1> position_shape{1};
        const std::array<std::int64_t, 2> logit_shape{1, static_cast<std::int64_t>(frames)};
        std::int64_t position_value = position;

        // The runtime takes mutable pointers for inputs it never writes.
        std::vector<Ort::Value> held;
        held.reserve(4 + 2 * now.size());
        held.push_back(Ort::Value::CreateTensor<float>(
            m.memory, const_cast<float*>(spectrogram), frames * mels, spect_shape.data(),
            spect_shape.size()));
        binding.BindInput(m.input_names[0].c_str(), held.back());
        held.push_back(Ort::Value::CreateTensor<std::int64_t>(
            m.memory, &position_value, 1, position_shape.data(), position_shape.size()));
        binding.BindInput(m.input_names[1].c_str(), held.back());
        held.push_back(Ort::Value::CreateTensor<float>(m.memory, beat_logits, frames,
                                                       logit_shape.data(), logit_shape.size()));
        binding.BindOutput(m.output_names[0].c_str(), held.back());
        held.push_back(Ort::Value::CreateTensor<float>(m.memory, downbeat_logits, frames,
                                                       logit_shape.data(), logit_shape.size()));
        binding.BindOutput(m.output_names[1].c_str(), held.back());
        for (std::size_t i = 0; i < now.size(); ++i) {
            const auto& shape = m.state_shapes[i];
            held.push_back(Ort::Value::CreateTensor<float>(m.memory, now[i].data(), now[i].size(),
                                                           shape.data(), shape.size()));
            binding.BindInput(m.input_names[i + 2].c_str(), held.back());
            held.push_back(Ort::Value::CreateTensor<float>(m.memory, next[i].data(),
                                                           next[i].size(), shape.data(),
                                                           shape.size()));
            binding.BindOutput(m.output_names[i + 2].c_str(), held.back());
        }
        m.session->Run(Ort::RunOptions{nullptr}, binding);
    } catch (const Ort::Exception& error) {
        reason_ = std::string("inference failed: ") + error.what();
        return false;
    }
    m.current = 1 - m.current;
    return true;
}

bool BeatThisLiveSession::runStep(void* context, const float* spectrogram, std::size_t frames,
                                  std::size_t mels, std::int64_t position, float* beat_logits,
                                  float* downbeat_logits) {
    auto* self = static_cast<BeatThisLiveSession*>(context);
    return self != nullptr &&
           self->step(spectrogram, frames, mels, position, beat_logits, downbeat_logits);
}

}  // namespace tiktak::ml
