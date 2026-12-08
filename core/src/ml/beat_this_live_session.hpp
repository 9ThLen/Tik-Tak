#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tiktak::ml {

// Beat This! Live's network, one step at a time, through ONNX Runtime.
//
// Part of tiktak_ml, not the core, for the reason BeatThisSession gives: the
// runtime is a third-party dependency the core does not carry. The core's
// BeatThisLiveFrontEnd reaches this through `runStep`, an ml::StepRunner, and a
// phone hands it something else with the same signature.
//
// The graph is the one models/export_beat_this_live.py writes: inputs `spect`
// (1, k, 128), `position` (1,) int64 and the state, outputs `beat` and
// `downbeat` (1, k) and the next state in the same order. The state — two
// frames of history per causal convolution and the window of rotated keys and
// values per time attention, 22 tensors — is held here, in two sets that swap
// after every step, so it is written once per step and never copied back.
//
// The work is Bánk Juhász, Gerhard Widmer and Jan Schlüter's, MIT licensed
// with its weights; see NOTICE.md.
class BeatThisLiveSession {
public:
    BeatThisLiveSession();
    ~BeatThisLiveSession();

    BeatThisLiveSession(const BeatThisLiveSession&) = delete;
    BeatThisLiveSession& operator=(const BeatThisLiveSession&) = delete;

    // Loads the graph and checks it has the step's shape. False on any
    // failure, with reason() set. One intra-op thread: the measured cost
    // (6.1 ms per frame on one laptop core) was measured that way, and a shell
    // that wants more can say so in its own session options later.
    bool open(const std::string& model_path);
    bool isOpen() const;
    const std::string& reason() const { return reason_; }

    // Floats of state carried between steps.
    std::size_t stateFloats() const;

    // `frames` new spectrogram rows in, `frames` beat and downbeat logits out.
    // Position 0 starts from zero state. False on any failure.
    bool step(const float* spectrogram, std::size_t frames, std::size_t mels,
              std::int64_t position, float* beat_logits, float* downbeat_logits);

    // `step` as an ml::StepRunner, `context` being the session.
    static bool runStep(void* context, const float* spectrogram, std::size_t frames,
                        std::size_t mels, std::int64_t position, float* beat_logits,
                        float* downbeat_logits);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string reason_;
};

}  // namespace tiktak::ml
