#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "dsp/resample.hpp"
#include "ml/beat_this.hpp"

namespace tiktak::ml {

// Beat This! Live, the causal Beat This!, as the live tracker's front end.
//
// The work is Bánk Juhász, Gerhard Widmer and Jan Schlüter's (ISMIR 2026),
// MIT licensed with its weights; see NOTICE.md. Nothing is retrained.
//
// **Why this model, measured rather than assumed.** In front of the same
// LiveTracker, each tuned on the same 100 GTZAN excerpts and read on 200 held
// out (research/eval/PREREGISTERED_live_vs_window.md): beat F 0.792 against
// 0.783 for offline Beat This! small0 re-run on a sliding six-second window,
// and 0.687 for BeatNet. The window ties it on clean audio and loses in the
// room (0.617 against 0.725 on the P1-B0 takes), and it delivers each frame
// 0.57 s late where this delivers it in 21 ms. Feeding the window's tempo to
// this one's anchor made it worse, not better.
//
// **What the core owns and what it does not.** Resampling to 22050 Hz, the
// log-mel features, framing, chunking and the clock are here. The network is
// not: it is a transformer with 22 tensors of state (15.8 MB at a window of 512
// frames), run through ONNX Runtime on a desktop and something else on a phone,
// and it reaches the core through one function pointer, exactly as the offline
// Beat This! does through ChunkRunner. The export and its parity against the
// published checkpoint are models/export_beat_this_live.py and
// research/eval/PREREGISTERED_beat_this_live_stream_parity.md.

// One step of the network: `frames` new rows of `mels` log-mel values in, the
// same number of beat and downbeat logits out. `position` is the index of the
// first of those frames since the stream began; the runner keeps the network's
// state between calls and must start from zero state whenever position is 0.
// False on any failure.
using StepRunner = bool (*)(void* context, const float* spectrogram, std::size_t frames,
                            std::size_t mels, std::int64_t position, float* beat_logits,
                            float* downbeat_logits);

struct BeatThisLiveConfig {
    // The rate the captured audio arrives at.
    double capture_rate = 48000.0;
    // Frames per runner call. A call costs nearly the same at one frame as at
    // four (onnxruntime on one laptop core, p95: 9.6 ms at one, 8.1 ms at
    // four), so four cut the cost per frame almost fourfold, at up to three
    // frames (60 ms) of extra delay. In research/eval/PREREGISTERED_live_vs_zero.md
    // four frames lost 0.008 of mean F against one on 679 held-out GTZAN
    // excerpts, and nothing on the room takes; the owner chose it on that
    // evidence (2026-12-10) for the phone measurement to start from.
    std::size_t chunk_frames = 4;
    // Frames the logits run ahead of their input: the checkpoint was trained
    // with its labels shifted this far, so logit t is about frame t + shift.
    // 1 for beat_this_live, 3 for beat_this_live_zero.
    int label_shift = 1;
};

class BeatThisLiveFrontEnd {
public:
    // The sliding-window width of the published checkpoints is 512 frames,
    // and a step of more frames than its window is not defined.
    static constexpr std::size_t kMaxChunk = 512;
    static constexpr std::size_t kMels = BeatThisFeatures::kMels;
    static constexpr double kFrameRate = BeatThisFeatures::kFrameRate;

    // Where each observation goes: the frame's time in the caller's clock, and
    // the probabilities of a beat and of a bar line there.
    using Sink = void (*)(void* context, double time_sec, double beat, double downbeat);

    BeatThisLiveFrontEnd(const BeatThisLiveConfig& config, StepRunner runner, void* context);

    const BeatThisLiveConfig& config() const { return config_; }

    // Forgets the stream: the next process() starts a new clock and the
    // network starts again from zero state.
    void reset();

    // Feeds captured audio, `stream_time_sec` being the time of samples[0].
    // Every frame this completes is run through the network (one runner call
    // per chunk_frames frames) and handed to `sink`. The clock is taken from
    // the first call after reset() and advanced by sample count after that, so
    // a shell whose device drops a buffer should reset().
    //
    // **The network runs inside this call.** That is milliseconds per frame,
    // which an audio callback cannot afford: a shell runs this on a worker and
    // passes the observations to the audio thread, where the tracker lives.
    //
    // False when the runner failed; the front end has then reset itself.
    bool process(double stream_time_sec, const float* samples, std::size_t n, Sink sink,
                 void* sink_context);

    // Frames that have been through the network since reset().
    std::int64_t position() const { return position_; }

    // How long after its own time a frame can be computed at the earliest:
    // half the mel window plus the resampler's look-ahead. Inference and
    // chunking come on top.
    double featureLatencySec() const;

private:
    void runPending(Sink sink, void* sink_context, bool& ok);

    BeatThisLiveConfig config_;
    StepRunner runner_;
    void* context_;
    dsp::StreamingResampler resampler_;
    BeatThisStreamingFeatures features_;

    static constexpr std::size_t kSlice = 4096;   // capture samples per inner pass
    std::vector<float> resampled_;
    std::vector<float> frames_;      // features for one slice
    std::vector<float> pending_;     // frames waiting for a full chunk
    std::size_t pending_count_ = 0;
    std::vector<float> beat_;
    std::vector<float> downbeat_;

    bool started_ = false;
    double origin_sec_ = 0.0;
    std::int64_t position_ = 0;
};

}  // namespace tiktak::ml
