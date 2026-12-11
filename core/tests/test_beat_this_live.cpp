#include "ml/beat_this_live.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "support.hpp"
#include "tiktak/tiktak.h"
#include "tracking/live.hpp"

using tiktak::ml::BeatThisLiveConfig;
using tiktak::ml::BeatThisLiveFrontEnd;

namespace {

// A stand-in for the network: stateless, so how the frames are grouped into
// calls cannot change what comes out, and with a logit that depends on the
// frame's own features, so a frame read from the wrong place would show.
struct FakeNetwork {
    std::vector<std::int64_t> positions;
    std::vector<std::size_t> sizes;
    std::int64_t fail_at = -1;

    static bool step(void* context, const float* spect, std::size_t frames, std::size_t mels,
                     std::int64_t position, float* beat, float* downbeat) {
        auto* self = static_cast<FakeNetwork*>(context);
        if (self->fail_at >= 0 && position >= self->fail_at) return false;
        self->positions.push_back(position);
        self->sizes.push_back(frames);
        for (std::size_t f = 0; f < frames; ++f) {
            double sum = 0.0;
            for (std::size_t m = 0; m < mels; ++m) sum += spect[f * mels + m];
            beat[f] = static_cast<float>(sum / static_cast<double>(mels) - 2.0);
            downbeat[f] = static_cast<float>(-sum / static_cast<double>(mels));
        }
        return true;
    }
};

struct Observation {
    double time;
    double beat;
    double downbeat;
};

void collect(void* context, double time, double beat, double downbeat) {
    static_cast<std::vector<Observation>*>(context)->push_back({time, beat, downbeat});
}

std::vector<Observation> run(BeatThisLiveFrontEnd& front, const std::vector<float>& audio,
                             double rate, double from_sec, std::size_t block = 480) {
    std::vector<Observation> out;
    for (std::size_t i = 0; i < audio.size(); i += block) {
        const std::size_t n = std::min(block, audio.size() - i);
        EXPECT_TRUE(front.process(from_sec + static_cast<double>(i) / rate, audio.data() + i, n,
                                  &collect, &out));
    }
    return out;
}

BeatThisLiveConfig config(double rate, std::size_t chunk = 1, int shift = 1) {
    BeatThisLiveConfig c;
    c.capture_rate = rate;
    c.chunk_frames = chunk;
    c.label_shift = shift;
    return c;
}

}  // namespace

// The checkpoint was trained with its labels moved a frame earlier, so logit t
// is a statement about frame t + 1, and that is the time the tracker must be
// told. A front end that stamped it at its own frame would put every beat
// 20 ms late — inside any matching tolerance, and wrong.
TEST(BeatThisLiveFrontEnd, StampsEachFrameAtItsOwnTimePlusTheLabelShift) {
    const std::vector<float> audio = tiktak::test::clickTrack(120.0, 2.0, 48000.0);
    for (const int shift : {1, 3}) {
        FakeNetwork network;
        BeatThisLiveFrontEnd front(config(48000.0, 1, shift), &FakeNetwork::step, &network);
        const std::vector<Observation> got = run(front, audio, 48000.0, 10.0);
        ASSERT_GT(got.size(), 90u);
        for (std::size_t i = 0; i < got.size(); ++i) {
            EXPECT_DOUBLE_EQ(got[i].time, 10.0 + static_cast<double>(i + shift) / 50.0) << i;
        }
    }
}

TEST(BeatThisLiveFrontEnd, ProbabilitiesAreTheSigmoidOfTheLogits) {
    const std::vector<float> audio = tiktak::test::clickTrack(100.0, 1.0, 22050.0);
    FakeNetwork network;
    BeatThisLiveFrontEnd front(config(22050.0), &FakeNetwork::step, &network);
    for (const Observation& o : run(front, audio, 22050.0, 0.0)) {
        EXPECT_GT(o.beat, 0.0);
        EXPECT_LT(o.beat, 1.0);
        EXPECT_GT(o.downbeat, 0.0);
        EXPECT_LT(o.downbeat, 1.0);
    }
}

// Chunking decides when the network runs, never what it answers. With a
// stateless stand-in every frame must come out the same whatever the chunk.
TEST(BeatThisLiveFrontEnd, ChunkingChangesWhenNotWhat) {
    const std::vector<float> audio = tiktak::test::clickTrack(131.0, 3.0, 44100.0);
    FakeNetwork one_network;
    FakeNetwork four_network;
    BeatThisLiveFrontEnd one(config(44100.0, 1), &FakeNetwork::step, &one_network);
    BeatThisLiveFrontEnd four(config(44100.0, 4), &FakeNetwork::step, &four_network);
    const std::vector<Observation> a = run(one, audio, 44100.0, 0.0);
    const std::vector<Observation> b = run(four, audio, 44100.0, 0.0);
    ASSERT_GE(a.size(), b.size());
    EXPECT_LT(a.size() - b.size(), 4u);
    for (std::size_t i = 0; i < b.size(); ++i) {
        EXPECT_EQ(a[i].time, b[i].time);
        EXPECT_EQ(a[i].beat, b[i].beat);
        EXPECT_EQ(a[i].downbeat, b[i].downbeat);
    }
    for (std::size_t size : four_network.sizes) EXPECT_EQ(size, 4u);
}

// Four frames a call is the chosen default (PREREGISTERED_live_vs_zero.md): a
// shell that sets nothing must get it, with positions stepping by four.
TEST(BeatThisLiveFrontEnd, DefaultsToFourFramesACall) {
    const std::vector<float> audio = tiktak::test::clickTrack(120.0, 2.0, 48000.0);
    FakeNetwork network;
    BeatThisLiveConfig defaults;
    EXPECT_EQ(defaults.chunk_frames, 4u);
    BeatThisLiveFrontEnd front(defaults, &FakeNetwork::step, &network);
    run(front, audio, 48000.0, 0.0);
    ASSERT_GT(network.sizes.size(), 20u);
    for (std::size_t i = 0; i < network.sizes.size(); ++i) {
        EXPECT_EQ(network.sizes[i], 4u);
        EXPECT_EQ(network.positions[i], static_cast<std::int64_t>(4 * i));
    }
}

// The network's state is the runner's, and position is how it knows where in
// the stream a step falls: contiguous from zero, and zero again after a reset,
// which is the runner's cue to start from zero state.
TEST(BeatThisLiveFrontEnd, PositionsAreContiguousFromZero) {
    const std::vector<float> audio = tiktak::test::clickTrack(90.0, 1.0, 48000.0);
    FakeNetwork network;
    BeatThisLiveFrontEnd front(config(48000.0), &FakeNetwork::step, &network);
    run(front, audio, 48000.0, 0.0);
    ASSERT_FALSE(network.positions.empty());
    for (std::size_t i = 0; i < network.positions.size(); ++i) {
        EXPECT_EQ(network.positions[i], static_cast<std::int64_t>(i));
    }
    EXPECT_EQ(front.position(), static_cast<std::int64_t>(network.positions.size()));

    front.reset();
    network.positions.clear();
    run(front, audio, 48000.0, 5.0);
    ASSERT_FALSE(network.positions.empty());
    EXPECT_EQ(network.positions.front(), 0);
}

// Half a stream is not a stream. A failed step loses the network's state, so
// the front end starts again — a new clock, position zero — rather than carry
// on as if the frames it lost had been seen.
TEST(BeatThisLiveFrontEnd, AFailedStepStartsTheStreamAgain) {
    const std::vector<float> audio = tiktak::test::clickTrack(120.0, 1.0, 48000.0);
    FakeNetwork network;
    network.fail_at = 10;
    BeatThisLiveFrontEnd front(config(48000.0), &FakeNetwork::step, &network);
    std::vector<Observation> out;
    EXPECT_FALSE(front.process(0.0, audio.data(), audio.size(), &collect, &out));
    EXPECT_EQ(out.size(), 10u);
    EXPECT_EQ(front.position(), 0);

    network.fail_at = -1;
    out.clear();
    EXPECT_TRUE(front.process(7.0, audio.data(), audio.size(), &collect, &out));
    ASSERT_FALSE(out.empty());
    EXPECT_DOUBLE_EQ(out.front().time, 7.0 + 1.0 / 50.0);
}

TEST(BeatThisLiveFrontEnd, ReportsHowLongAFrameWaitsForItsFeatures) {
    FakeNetwork network;
    const BeatThisLiveFrontEnd model_rate(config(22050.0), &FakeNetwork::step, &network);
    EXPECT_DOUBLE_EQ(model_rate.featureLatencySec(), 512.0 / 22050.0);
    // 48 kHz adds the resampler's look-ahead: 22 input samples, under half a
    // millisecond.
    const BeatThisLiveFrontEnd device_rate(config(48000.0), &FakeNetwork::step, &network);
    EXPECT_GT(device_rate.featureLatencySec(), 512.0 / 22050.0);
    EXPECT_LT(device_rate.featureLatencySec(), 512.0 / 22050.0 + 0.0005);
}

// The two settings the registered comparison moved, the window those runs
// had, and nothing else.
TEST(TuneForBeatThisLive, MovesTheGainThePriorRateAndTheWindowAndNothingElse) {
    tiktak::tracking::LiveConfig shipped;
    tiktak::tracking::LiveConfig tuned;
    tiktak::tracking::tuneForBeatThisLive(tuned);
    EXPECT_DOUBLE_EQ(tuned.filter.observation_gain, 18.0);
    EXPECT_DOUBLE_EQ(tuned.filter.prior_rate, 1.6);
    EXPECT_EQ(tuned.filter.beat_window, 1.5 * (512.0 / 22050.0) / (60.0 / 150.0));
    EXPECT_DOUBLE_EQ(tuned.filter.onset_exponent, shipped.filter.onset_exponent);
    EXPECT_DOUBLE_EQ(tuned.filter.prior_centre_bpm, shipped.filter.prior_centre_bpm);
    EXPECT_DOUBLE_EQ(tuned.anchor_width_octaves, shipped.anchor_width_octaves);
}

// The window is the GTZAN one whatever the capture rate: the floor used to
// give 0.0871 at 22,050 Hz through the analysis ODF and 0.05 at 48 kHz, and the
// pinned value has to equal the first to the last bit so that nothing measured
// at 22,050 Hz moves.
TEST(TuneForBeatThisLive, RunsTheGtzanWindowAtEveryCaptureRate) {
    using tiktak::tracking::LiveConfig;
    using tiktak::tracking::LiveTracker;
    LiveConfig analysis;
    analysis.odf.sampleRate = 22050.0;
    analysis.odf.hopSize = 512;
    const double gtzan = LiveTracker(analysis).beatWindow();
    tiktak::tracking::tuneForBeatThisLive(analysis);
    EXPECT_EQ(LiveTracker(analysis).beatWindow(), gtzan);

    for (const double rate : {16000.0, 22050.0, 44100.0, 48000.0, 96000.0}) {
        LiveConfig capture = tiktak::tracking::liveConfigFor(rate);
        tiktak::tracking::tuneForBeatThisLive(capture);
        EXPECT_EQ(LiveTracker(capture).beatWindow(), gtzan) << rate;
    }
}

// The C API is the same path, not a second one: a shell going through
// tiktak.h must hear exactly the beats the core's own classes produce, at the
// capture rate a phone records at, with the tracker tuned the same way.
namespace {

int apiStep(void* context, const float* spectrogram, size_t frames, size_t mels,
            int64_t position, float* beat_logits, float* downbeat_logits) {
    return FakeNetwork::step(context, spectrogram, frames, mels, position, beat_logits,
                             downbeat_logits)
               ? 1
               : 0;
}

}  // namespace

TEST(BeatThisLiveApiParity, TheCApiHandsOutTheCoresBeatsExactly) {
    constexpr double kRate = 48000.0;
    constexpr std::size_t kBlock = 512;
    const std::vector<float> audio = tiktak::test::clickTrack(126.0, 30.0, kRate);

    // The core's classes, as dump_analysis and the desktop shell use them.
    FakeNetwork core_network;
    BeatThisLiveFrontEnd core_front(BeatThisLiveConfig{kRate, 4, 1}, &FakeNetwork::step,
                                    &core_network);
    tiktak::tracking::LiveConfig tracker_config = tiktak::tracking::liveConfigFor(kRate);
    tiktak::tracking::tuneForBeatThisLive(tracker_config);
    tiktak::tracking::LiveTracker core_tracker(tracker_config);

    // The C API, from its defaults.
    FakeNetwork api_network;
    tt_beat_this_live_config front_cfg;
    tt_beat_this_live_config_defaults(&front_cfg, kRate);
    tt_beat_this_live* api_front = tt_beat_this_live_create(&front_cfg, &apiStep, &api_network, nullptr);
    tt_live_config live_cfg;
    tt_live_config_defaults(&live_cfg, kRate);
    tt_live* api_tracker = tt_live_create_for_beat_this_live(&live_cfg, nullptr);
    ASSERT_NE(api_front, nullptr);
    ASSERT_NE(api_tracker, nullptr);

    std::vector<Observation> core_seen;
    std::vector<Observation> api_seen;
    std::vector<double> core_beats;
    std::vector<double> api_beats;
    std::size_t core_done = 0;
    std::size_t api_done = 0;
    double now = 0.0;
    for (std::size_t i = 0; i + kBlock <= audio.size(); i += kBlock) {
        ASSERT_TRUE(core_front.process(now, audio.data() + i, kBlock, &collect, &core_seen));
        ASSERT_EQ(tt_beat_this_live_process(api_front, now, audio.data() + i, kBlock, &collect,
                                            &api_seen),
                  1);
        now += static_cast<double>(kBlock) / kRate;
        for (; core_done < core_seen.size(); ++core_done) {
            const Observation& o = core_seen[core_done];
            core_tracker.observe(o.time, o.beat, o.downbeat);
        }
        for (; api_done < api_seen.size(); ++api_done) {
            const Observation& o = api_seen[api_done];
            tt_live_observe(api_tracker, o.time, o.beat, o.downbeat);
        }
        double beat = 0.0;
        while (core_tracker.takeBeat(now, 0.05, &beat)) core_beats.push_back(beat);
        while (tt_live_take_beat(api_tracker, now, 0.05, &beat)) api_beats.push_back(beat);
    }

    ASSERT_EQ(core_seen.size(), api_seen.size());
    for (std::size_t i = 0; i < core_seen.size(); ++i) {
        EXPECT_EQ(core_seen[i].time, api_seen[i].time);
        EXPECT_EQ(core_seen[i].beat, api_seen[i].beat);
        EXPECT_EQ(core_seen[i].downbeat, api_seen[i].downbeat);
    }
    ASSERT_GT(core_beats.size(), 10u);
    EXPECT_EQ(core_beats, api_beats);

    tt_beat_this_live_destroy(api_front);
    tt_live_destroy(api_tracker);
}
