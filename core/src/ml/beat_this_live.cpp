#include "ml/beat_this_live.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tiktak::ml {
namespace {

double sigmoid(float logit) { return 1.0 / (1.0 + std::exp(-static_cast<double>(logit))); }

}  // namespace

BeatThisLiveFrontEnd::BeatThisLiveFrontEnd(const BeatThisLiveConfig& config, StepRunner runner,
                                           void* context)
    : config_(config),
      runner_(runner),
      context_(context),
      resampler_(config.capture_rate, BeatThisFeatures::kModelRate) {
    config_.chunk_frames = std::clamp<std::size_t>(config_.chunk_frames, 1, kMaxChunk);
    resampled_.assign(resampler_.maxOutput(kSlice), 0.0f);
    frames_.assign(BeatThisStreamingFeatures::maxFrames(resampled_.size()) * kMels, 0.0f);
    pending_.assign(config_.chunk_frames * kMels, 0.0f);
    beat_.assign(config_.chunk_frames, 0.0f);
    downbeat_.assign(config_.chunk_frames, 0.0f);
}

void BeatThisLiveFrontEnd::reset() {
    resampler_.reset();
    features_.reset();
    pending_count_ = 0;
    started_ = false;
    origin_sec_ = 0.0;
    position_ = 0;
}

double BeatThisLiveFrontEnd::featureLatencySec() const {
    const double half_window = static_cast<double>(BeatThisFeatures::kFftSize / 2) /
                               BeatThisFeatures::kModelRate;
    // The resampler emits a sample once the last input under its filter is
    // in; for 48 kHz that is 22 input samples after the sample's own time.
    const dsp::Resampler design(config_.capture_rate, BeatThisFeatures::kModelRate);
    const double ahead = design.up() == design.down()
                             ? 0.0
                             : static_cast<double>(design.half()) /
                                   static_cast<double>(design.up()) / config_.capture_rate;
    return half_window + ahead;
}

void BeatThisLiveFrontEnd::runPending(Sink sink, void* sink_context, bool& ok) {
    const std::size_t frames = pending_count_;
    pending_count_ = 0;
    if (!ok || frames == 0) return;
    if (runner_ == nullptr ||
        !runner_(context_, pending_.data(), frames, kMels, position_, beat_.data(),
                 downbeat_.data())) {
        ok = false;
        return;
    }
    for (std::size_t i = 0; i < frames; ++i) {
        const double frame = static_cast<double>(position_ + static_cast<std::int64_t>(i) +
                                                 config_.label_shift);
        if (sink != nullptr) {
            sink(sink_context, origin_sec_ + frame / kFrameRate, sigmoid(beat_[i]),
                 sigmoid(downbeat_[i]));
        }
    }
    position_ += static_cast<std::int64_t>(frames);
}

bool BeatThisLiveFrontEnd::process(double stream_time_sec, const float* samples, std::size_t n,
                                   Sink sink, void* sink_context) {
    if (samples == nullptr || n == 0) return true;
    if (!started_) {
        started_ = true;
        origin_sec_ = stream_time_sec;
    }
    bool ok = true;
    for (std::size_t done = 0; done < n && ok; done += kSlice) {
        const std::size_t take = std::min(kSlice, n - done);
        const std::size_t made = resampler_.process(samples + done, take, resampled_.data());
        const std::size_t count = features_.process(resampled_.data(), made, frames_.data());
        for (std::size_t f = 0; f < count && ok; ++f) {
            std::memcpy(pending_.data() + pending_count_ * kMels, frames_.data() + f * kMels,
                        kMels * sizeof(float));
            if (++pending_count_ == config_.chunk_frames) runPending(sink, sink_context, ok);
        }
    }
    if (!ok) reset();
    return ok;
}

}  // namespace tiktak::ml
