// Exercises the public C API exactly as a platform shell would — through the
// header alone, with no access to the C++ internals.
#include "tiktak/tiktak.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "support.hpp"

namespace {

constexpr double kSampleRate = 48000.0;

struct OdfHandle {
    tt_odf* ptr = nullptr;
    ~OdfHandle() { tt_odf_destroy(ptr); }
};

}  // namespace

TEST(Api, ReportsItsVersion) {
    ASSERT_NE(tt_version(), nullptr);
    EXPECT_EQ(std::string(tt_version()), "0.1.0");
}

TEST(Api, StatusStringsAreAlwaysPresent) {
    for (tt_status s : {TT_OK, TT_ERR_INVALID_ARG, TT_ERR_OUT_OF_MEMORY, TT_ERR_UNSUPPORTED}) {
        ASSERT_NE(tt_status_string(s), nullptr);
        EXPECT_FALSE(std::string(tt_status_string(s)).empty());
    }
    EXPECT_NE(tt_status_string(static_cast<tt_status>(9999)), nullptr);
}

TEST(Api, DefaultsAreUsable) {
    tt_odf_config cfg;
    tt_odf_config_defaults(&cfg, kSampleRate);

    EXPECT_DOUBLE_EQ(cfg.sample_rate, kSampleRate);
    EXPECT_EQ(cfg.frame_size, 2048u);
    EXPECT_EQ(cfg.hop_size, 512u);
    EXPECT_EQ(cfg.mel_bands, 81u);
    EXPECT_EQ(cfg.whitening, 1);

    tt_status status = TT_ERR_UNSUPPORTED;
    OdfHandle odf{tt_odf_create(&cfg, &status)};
    EXPECT_EQ(status, TT_OK);
    ASSERT_NE(odf.ptr, nullptr);
}

TEST(Api, ZeroedConfigFallsBackToDefaults) {
    // A caller should be able to memset the struct, set the sample rate, and get
    // a working analyser.
    tt_odf_config cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.sample_rate = kSampleRate;

    tt_status status = TT_ERR_UNSUPPORTED;
    OdfHandle odf{tt_odf_create(&cfg, &status)};
    EXPECT_EQ(status, TT_OK);
    ASSERT_NE(odf.ptr, nullptr);

    EXPECT_NEAR(tt_odf_latency_sec(odf.ptr), 2048.0 * 0.5 / kSampleRate, 1e-12);
}

TEST(Api, RejectsBadConfigs) {
    tt_status status = TT_OK;
    EXPECT_EQ(tt_odf_create(nullptr, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    tt_odf_config cfg;
    tt_odf_config_defaults(&cfg, kSampleRate);
    cfg.frame_size = 1000;  // not a power of two
    status = TT_OK;
    EXPECT_EQ(tt_odf_create(&cfg, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    tt_odf_config_defaults(&cfg, -1.0);
    status = TT_OK;
    EXPECT_EQ(tt_odf_create(&cfg, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);
}

TEST(Api, AcceptsNullStatusOut) {
    tt_odf_config cfg;
    tt_odf_config_defaults(&cfg, kSampleRate);
    OdfHandle odf{tt_odf_create(&cfg, nullptr)};
    EXPECT_NE(odf.ptr, nullptr);
    EXPECT_EQ(tt_odf_create(nullptr, nullptr), nullptr);
}

TEST(Api, NullHandleIsHarmless) {
    tt_odf_destroy(nullptr);
    tt_odf_reset(nullptr);
    EXPECT_EQ(tt_odf_frames_available(nullptr, 1024), 0u);
    EXPECT_DOUBLE_EQ(tt_odf_latency_sec(nullptr), 0.0);

    tt_odf_frame frame;
    size_t dropped = 123;
    EXPECT_EQ(tt_odf_process(nullptr, nullptr, 0, &frame, 1, &dropped), 0u);
    EXPECT_EQ(dropped, 0u);
}

TEST(Api, ProducesFramesAtTheAdvertisedRate) {
    tt_odf_config cfg;
    tt_odf_config_defaults(&cfg, kSampleRate);
    OdfHandle odf{tt_odf_create(&cfg, nullptr)};
    ASSERT_NE(odf.ptr, nullptr);

    const auto input = tiktak::test::sine(48000, 440.0, kSampleRate, 0.5f);
    const size_t predicted = tt_odf_frames_available(odf.ptr, input.size());

    std::vector<tt_odf_frame> frames(predicted + 8);
    size_t dropped = 0;
    const size_t written = tt_odf_process(odf.ptr, input.data(), input.size(),
                                          frames.data(), frames.size(), &dropped);

    EXPECT_EQ(written, predicted);
    EXPECT_EQ(dropped, 0u);
    ASSERT_GT(written, 0u);

    const double hopSec = 512.0 / kSampleRate;
    for (size_t i = 1; i < written; ++i) {
        EXPECT_NEAR(frames[i].time_sec - frames[i - 1].time_sec, hopSec, 1e-9)
            << "at frame " << i;
    }
}

TEST(Api, ReportsDroppedFramesWhenTheBufferIsTooSmall) {
    tt_odf_config cfg;
    tt_odf_config_defaults(&cfg, kSampleRate);
    OdfHandle odf{tt_odf_create(&cfg, nullptr)};
    ASSERT_NE(odf.ptr, nullptr);

    const auto input = tiktak::test::silence(48000);
    const size_t expected = tt_odf_frames_available(odf.ptr, input.size());
    ASSERT_GT(expected, 3u);

    tt_odf_frame frames[3];
    size_t dropped = 0;
    const size_t written =
        tt_odf_process(odf.ptr, input.data(), input.size(), frames, 3, &dropped);

    EXPECT_EQ(written, 3u);
    EXPECT_EQ(dropped, expected - 3);
}

TEST(Api, SurvivesArbitraryBlockSizes) {
    tt_odf_config cfg;
    tt_odf_config_defaults(&cfg, kSampleRate);
    cfg.frame_size = 1024;
    cfg.hop_size = 256;

    OdfHandle odf{tt_odf_create(&cfg, nullptr)};
    ASSERT_NE(odf.ptr, nullptr);

    auto input = tiktak::test::silence(20000);
    tiktak::test::addBurst(input, 6000, 3000, 300.0, kSampleRate, 0.7f);

    std::vector<tt_odf_frame> collected;
    const size_t block = 137;  // deliberately not a multiple of the hop
    for (size_t pos = 0; pos < input.size(); pos += block) {
        const size_t take = std::min(block, input.size() - pos);

        tt_odf_frame out[4];
        size_t dropped = 0;
        const size_t written =
            tt_odf_process(odf.ptr, input.data() + pos, take, out, 4, &dropped);

        EXPECT_EQ(dropped, 0u) << "a 4-frame buffer should cover a " << block
                               << "-sample block";
        collected.insert(collected.end(), out, out + written);
    }

    ASSERT_FALSE(collected.empty());

    float peak = 0.0f;
    double peakTime = 0.0;
    for (const auto& frame : collected) {
        if (frame.full > peak) {
            peak = frame.full;
            peakTime = frame.time_sec;
        }
    }

    EXPECT_GT(peak, 0.0f);
    EXPECT_NEAR(peakTime, 6000.0 / kSampleRate, 0.03);
}

TEST(Api, ResetRestartsTheStreamClock) {
    tt_odf_config cfg;
    tt_odf_config_defaults(&cfg, kSampleRate);
    OdfHandle odf{tt_odf_create(&cfg, nullptr)};
    ASSERT_NE(odf.ptr, nullptr);

    const auto input = tiktak::test::silence(48000);
    std::vector<tt_odf_frame> frames(256);

    const size_t first =
        tt_odf_process(odf.ptr, input.data(), input.size(), frames.data(), frames.size(), nullptr);
    ASSERT_GT(first, 1u);
    const double lastTime = frames[first - 1].time_sec;
    EXPECT_GT(lastTime, 0.5);

    tt_odf_reset(odf.ptr);

    const size_t second =
        tt_odf_process(odf.ptr, input.data(), input.size(), frames.data(), frames.size(), nullptr);
    EXPECT_EQ(second, first);
    EXPECT_LT(frames[0].time_sec, 0.05);
}

/* -------------------------------------------------------------- scheduler -- */

namespace {

struct SchedulerHandle {
    tt_scheduler* ptr = nullptr;
    ~SchedulerHandle() { tt_scheduler_destroy(ptr); }
};

tt_scheduler_config beatsOnly(double bpm = 120.0) {
    tt_scheduler_config cfg;
    tt_scheduler_config_defaults(&cfg);
    cfg.bpm = bpm;
    cfg.channel_enabled[TT_CHANNEL_HAPTIC] = 0;
    cfg.channel_enabled[TT_CHANNEL_VISUAL] = 0;
    return cfg;
}

}  // namespace

TEST(SchedulerApi, DefaultsAreUsable) {
    tt_scheduler_config cfg;
    tt_scheduler_config_defaults(&cfg);
    EXPECT_DOUBLE_EQ(cfg.bpm, 120.0);
    EXPECT_EQ(cfg.beats_per_bar, 4);
    EXPECT_EQ(cfg.subdivisions, 1);

    tt_status status = TT_ERR_UNSUPPORTED;
    SchedulerHandle scheduler{tt_scheduler_create(&cfg, &status)};
    EXPECT_EQ(status, TT_OK);
    ASSERT_NE(scheduler.ptr, nullptr);
    EXPECT_EQ(tt_scheduler_running(scheduler.ptr), 0);
}

TEST(SchedulerApi, ZeroedConfigFallsBackToDefaults) {
    tt_scheduler_config cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.channel_enabled[TT_CHANNEL_AUDIO] = 1;

    SchedulerHandle scheduler{tt_scheduler_create(&cfg, nullptr)};
    ASSERT_NE(scheduler.ptr, nullptr);

    tt_scheduler_start(scheduler.ptr, 0.0);
    EXPECT_NEAR(tt_scheduler_step_time(scheduler.ptr, 2), 1.0, 1e-12);  // 120 BPM
}

TEST(SchedulerApi, NullHandleIsHarmless) {
    tt_scheduler_destroy(nullptr);
    tt_scheduler_start(nullptr, 0.0);
    tt_scheduler_stop(nullptr);
    tt_scheduler_set_tempo(nullptr, 120.0);
    tt_scheduler_align_to(nullptr, 1.0, 1.0);

    EXPECT_EQ(tt_scheduler_running(nullptr), 0);
    EXPECT_EQ(tt_scheduler_late_count(nullptr), 0u);
    EXPECT_DOUBLE_EQ(tt_scheduler_step_time(nullptr, 3), 0.0);

    tt_event event;
    size_t dropped = 99;
    EXPECT_EQ(tt_scheduler_pull(nullptr, 0.0, &event, 1, &dropped), 0u);
    EXPECT_EQ(dropped, 0u);
}

TEST(SchedulerApi, RejectsBadConfig) {
    tt_status status = TT_OK;
    EXPECT_EQ(tt_scheduler_create(nullptr, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    tt_scheduler_config cfg = beatsOnly();
    cfg.latency_sec[TT_CHANNEL_AUDIO] = 100.0;  // absurd
    status = TT_OK;
    EXPECT_EQ(tt_scheduler_create(&cfg, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);
}

TEST(SchedulerApi, DeliversBeatsOnTheGrid) {
    tt_scheduler_config cfg = beatsOnly(120.0);
    SchedulerHandle scheduler{tt_scheduler_create(&cfg, nullptr)};
    ASSERT_NE(scheduler.ptr, nullptr);

    tt_scheduler_start(scheduler.ptr, 5.0);
    EXPECT_EQ(tt_scheduler_running(scheduler.ptr), 1);

    std::vector<tt_event> collected;
    tt_event buffer[64];
    for (double now = 5.0; now < 9.0; now += 0.01) {
        const size_t count = tt_scheduler_pull(scheduler.ptr, now, buffer, 64, nullptr);
        collected.insert(collected.end(), buffer, buffer + count);
    }

    ASSERT_GE(collected.size(), 8u);
    for (size_t i = 0; i < collected.size(); ++i) {
        EXPECT_NEAR(collected[i].beat_time_sec, 5.0 + 0.5 * static_cast<double>(i), 1e-12);
        EXPECT_EQ(collected[i].channel, TT_CHANNEL_AUDIO);
        EXPECT_EQ(collected[i].kind, i % 4 == 0 ? TT_BEAT_DOWNBEAT : TT_BEAT_BEAT);
        EXPECT_EQ(collected[i].beat_in_bar, static_cast<int>(i % 4));
    }
}

TEST(SchedulerApi, PullBeyondTheStagingBatchIsContiguous) {
    // The C shim stages through a fixed stack buffer; a request larger than one
    // batch must still come back as one unbroken run of events.
    tt_scheduler_config cfg = beatsOnly(600.0);  // fast, so many fit in the horizon
    cfg.lookahead_sec = 8.0;

    SchedulerHandle scheduler{tt_scheduler_create(&cfg, nullptr)};
    ASSERT_NE(scheduler.ptr, nullptr);
    tt_scheduler_start(scheduler.ptr, 0.0);

    std::vector<tt_event> buffer(100);
    const size_t count = tt_scheduler_pull(scheduler.ptr, 0.0, buffer.data(), buffer.size(),
                                           nullptr);

    ASSERT_GT(count, 40u) << "expected more events than one staging batch";
    for (size_t i = 1; i < count; ++i) {
        EXPECT_EQ(buffer[i].step, buffer[i - 1].step + 1) << "gap at index " << i;
        EXPECT_GT(buffer[i].beat_time_sec, buffer[i - 1].beat_time_sec);
    }
}

TEST(SchedulerApi, LatencyIsCompensatedPerChannel) {
    tt_scheduler_config cfg;
    tt_scheduler_config_defaults(&cfg);
    cfg.lookahead_sec = 0.5;
    cfg.latency_sec[TT_CHANNEL_AUDIO] = 0.030;
    cfg.latency_sec[TT_CHANNEL_HAPTIC] = 0.015;
    cfg.latency_sec[TT_CHANNEL_VISUAL] = 0.008;

    SchedulerHandle scheduler{tt_scheduler_create(&cfg, nullptr)};
    ASSERT_NE(scheduler.ptr, nullptr);
    tt_scheduler_start(scheduler.ptr, 0.0);

    tt_event buffer[64];
    const size_t count = tt_scheduler_pull(scheduler.ptr, 0.0, buffer, 64, nullptr);
    ASSERT_GE(count, 3u);

    const double expected[TT_CHANNEL_COUNT] = {0.030, 0.015, 0.008};
    for (size_t i = 0; i < count; ++i) {
        EXPECT_NEAR(buffer[i].time_sec,
                    buffer[i].beat_time_sec - expected[buffer[i].channel], 1e-12);
    }
}

TEST(SchedulerApi, ReportsLateDrops) {
    tt_scheduler_config cfg = beatsOnly(120.0);
    SchedulerHandle scheduler{tt_scheduler_create(&cfg, nullptr)};
    ASSERT_NE(scheduler.ptr, nullptr);

    tt_scheduler_start(scheduler.ptr, 0.0);

    tt_event buffer[64];
    size_t dropped = 0;
    tt_scheduler_pull(scheduler.ptr, 30.0, buffer, 64, &dropped);

    EXPECT_GT(dropped, 0u);
    EXPECT_EQ(tt_scheduler_late_count(scheduler.ptr), dropped);
}

TEST(SchedulerApi, TempoChangeKeepsTheGridMonotonic) {
    tt_scheduler_config cfg = beatsOnly(100.0);
    SchedulerHandle scheduler{tt_scheduler_create(&cfg, nullptr)};
    ASSERT_NE(scheduler.ptr, nullptr);
    tt_scheduler_start(scheduler.ptr, 0.0);

    std::vector<tt_event> collected;
    tt_event buffer[64];
    for (double now = 0.0; now < 8.0; now += 0.01) {
        const size_t count = tt_scheduler_pull(scheduler.ptr, now, buffer, 64, nullptr);
        collected.insert(collected.end(), buffer, buffer + count);
        if (now > 3.0 && now < 3.011) tt_scheduler_set_tempo(scheduler.ptr, 165.0);
    }

    ASSERT_GT(collected.size(), 10u);
    for (size_t i = 1; i < collected.size(); ++i) {
        EXPECT_GT(collected[i].beat_time_sec, collected[i - 1].beat_time_sec);
    }
}

TEST(SchedulerApi, AlignToSnapsThePhase) {
    tt_scheduler_config cfg = beatsOnly(120.0);
    SchedulerHandle scheduler{tt_scheduler_create(&cfg, nullptr)};
    ASSERT_NE(scheduler.ptr, nullptr);

    tt_scheduler_start(scheduler.ptr, 0.0);
    tt_scheduler_align_to(scheduler.ptr, 4.37, 4.0);

    tt_event buffer[64];
    std::vector<tt_event> collected;
    for (double now = 4.0; now < 7.0; now += 0.01) {
        const size_t count = tt_scheduler_pull(scheduler.ptr, now, buffer, 64, nullptr);
        collected.insert(collected.end(), buffer, buffer + count);
    }

    ASSERT_GE(collected.size(), 4u);
    for (const auto& event : collected) {
        const double beats = (event.beat_time_sec - 4.37) / 0.5;
        EXPECT_NEAR(beats, std::round(beats), 1e-9);
    }
}

/* --------------------------------------------------------------- offline -- */

namespace {

using tiktak::test::clickTrack;

constexpr double kOfflineRate = 48000.0;

// RAII around the C handle so a failing assertion cannot leak it.
struct Offline {
    explicit Offline(const tt_offline_config& cfg) {
        handle = tt_offline_create(&cfg, &status);
    }
    ~Offline() { tt_offline_destroy(handle); }
    Offline(const Offline&) = delete;
    Offline& operator=(const Offline&) = delete;

    tt_offline* handle = nullptr;
    tt_status status = TT_OK;
};

tt_offline_config offlineDefaults() {
    tt_offline_config cfg;
    tt_offline_config_defaults(&cfg, kOfflineRate);
    return cfg;
}

std::vector<double> readBeats(const tt_offline* offline) {
    std::vector<double> beats(tt_offline_beat_count(offline));
    if (!beats.empty()) tt_offline_beats(offline, beats.data(), beats.size());
    return beats;
}

}  // namespace

TEST(OfflineApi, AnalysesAClickTrackEndToEnd) {
    const std::vector<float> audio = clickTrack(120.0, 20.0, kOfflineRate);

    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);
    EXPECT_EQ(offline.status, TT_OK);

    EXPECT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    EXPECT_EQ(tt_offline_finish(offline.handle), TT_OK);

    EXPECT_NEAR(tt_offline_bpm(offline.handle), 120.0, 4.0);
    EXPECT_GT(tt_offline_confidence(offline.handle), 0.3);
    EXPECT_GT(tt_offline_frame_count(offline.handle), 0u);

    const std::vector<double> beats = readBeats(offline.handle);
    ASSERT_GT(beats.size(), 30u);
    for (std::size_t i = 1; i < beats.size(); ++i) {
        EXPECT_GT(beats[i], beats[i - 1]) << "at beat " << i;
    }
}

TEST(OfflineApi, FindsTheBarLinesOfATrackThatHasThem) {
    // Two beats of pickup, so this proves the bar line is found rather than
    // assumed to be at the start of the file.
    const std::vector<float> audio = tiktak::test::bandTrack(120.0, 8, 4, kOfflineRate, 2);

    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);

    EXPECT_EQ(tt_offline_beats_per_bar(offline.handle), 4);
    EXPECT_GT(tt_offline_downbeat_strength(offline.handle), 0.5);
    EXPECT_GT(tt_offline_downbeat_phase_margin(offline.handle), 0.3);

    const std::size_t count = tt_offline_downbeat_count(offline.handle);
    ASSERT_GT(count, 4u);
    std::vector<double> bars(count);
    ASSERT_EQ(tt_offline_downbeats(offline.handle, bars.data(), bars.size()), count);

    // A quarter of the beats, and every one of them on a real bar line: at
    // 120 BPM in four with two beats of pickup, that is every odd second.
    EXPECT_NEAR(static_cast<double>(count),
                static_cast<double>(tt_offline_beat_count(offline.handle)) / 4.0, 1.5);
    for (double t : bars) {
        const double n = (t - 1.0) / 2.0;
        EXPECT_LT(std::abs(n - std::round(n)), 0.05) << "bar line at " << t;
    }

    // The copy respects capacity like every other array out of this API.
    std::vector<double> two(2);
    EXPECT_EQ(tt_offline_downbeats(offline.handle, two.data(), 2), 2u);
    EXPECT_DOUBLE_EQ(two[0], bars[0]);

    // One phase throughout, so the offset a player is handed is the grid
    // index of the first bar line — counted in the grid's beats, which need
    // not start at the audio's first one.
    std::vector<double> beats(tt_offline_beat_count(offline.handle));
    tt_offline_beats(offline.handle, beats.data(), beats.size());
    const auto first = std::lower_bound(beats.begin(), beats.end(), bars[0] - 1e-9);
    EXPECT_EQ(tt_offline_downbeat_offset(offline.handle),
              static_cast<int>(first - beats.begin()));
}

namespace {

// A stand-in for the network behind tt_offline_set_model: "beat" wherever the
// frame is loud, graded as a real logit is. It only has to be a good model of
// the tone track below for the test to check the boundary — that the core
// calls the shell's function, uses what it returns, and says so.
struct LoudnessModel {
    int calls = 0;
    int fail = 0;
};

int loudnessChunk(void* context, const float* spectrogram, size_t frames, size_t mels,
                  float* beat_logits, float* downbeat_logits) {
    auto* model = static_cast<LoudnessModel*>(context);
    ++model->calls;
    if (model->fail) return 0;
    for (size_t j = 0; j < frames; ++j) {
        float loudness = 0.0f;
        for (size_t m = 0; m < mels; ++m) loudness += spectrogram[j * mels + m];
        beat_logits[j] = loudness - 5.0f;
        downbeat_logits[j] = -8.0f;
    }
    return 1;
}

std::vector<float> smoothPulse(double bpm, double seconds, double rate) {
    std::vector<float> out(static_cast<std::size_t>(seconds * rate), 0.0f);
    const auto burst = static_cast<std::size_t>(0.06 * rate);
    for (double t = 1.0; t + 0.1 < seconds; t += 60.0 / bpm) {
        tiktak::test::addSmoothTone(out, static_cast<std::size_t>(t * rate) - burst / 2,
                                    burst, 4000.0, rate);
    }
    return out;
}

}  // namespace

TEST(OfflineApi, TheLearnedFrontEndIsTheShellsNetworkAndTheCoresEverythingElse) {
    const std::vector<float> audio = smoothPulse(120.0, 20.0, kOfflineRate);

    LoudnessModel model;
    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_set_model(offline.handle, &loudnessChunk, &model, 7), TT_OK);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);

    EXPECT_GT(model.calls, 0) << "the core never called the shell's network";
    EXPECT_EQ(tt_offline_grid_learned(offline.handle), 1);
    EXPECT_NEAR(tt_offline_bpm(offline.handle), 120.0, 1.0);
    std::vector<double> beats(tt_offline_beat_count(offline.handle));
    ASSERT_GT(beats.size(), 30u);
    tt_offline_beats(offline.handle, beats.data(), beats.size());
    for (double beat : beats) {
        const double n = (beat - 1.0) / 0.5;
        EXPECT_LT(std::fabs(n - std::round(n)) * 0.5, 0.025) << "beat at " << beat;
    }

    // Too late once audio has gone by unkept.
    EXPECT_EQ(tt_offline_set_model(offline.handle, &loudnessChunk, &model, 7),
              TT_ERR_INVALID_ARG);
}

TEST(OfflineApi, AFailingNetworkStillLeavesTheUserAGrid) {
    const std::vector<float> audio = smoothPulse(120.0, 20.0, kOfflineRate);
    LoudnessModel model;
    model.fail = 1;
    Offline offline{offlineDefaults()};
    ASSERT_EQ(tt_offline_set_model(offline.handle, &loudnessChunk, &model, 7), TT_OK);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);
    EXPECT_EQ(tt_offline_grid_learned(offline.handle), 0);
    EXPECT_GT(tt_offline_beat_count(offline.handle), 0u) << "the onset path answered instead";
}

TEST(OfflineApi, AModelNeedsAnIdentityAndCanBeRemoved) {
    LoudnessModel model;
    Offline offline{offlineDefaults()};
    EXPECT_EQ(tt_offline_set_model(offline.handle, &loudnessChunk, &model, 0),
              TT_ERR_INVALID_ARG) << "the cache could not tell this model from none";
    EXPECT_EQ(tt_offline_set_model(nullptr, &loudnessChunk, &model, 7), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_offline_set_model(offline.handle, &loudnessChunk, &model, 7), TT_OK);
    EXPECT_EQ(tt_offline_set_model(offline.handle, nullptr, nullptr, 0), TT_OK);

    const std::vector<float> audio = smoothPulse(120.0, 12.0, kOfflineRate);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);
    EXPECT_EQ(model.calls, 0);
    EXPECT_EQ(tt_offline_grid_learned(offline.handle), 0);
    EXPECT_EQ(tt_offline_grid_learned(nullptr), 0);
}

TEST(OfflineApi, BarLinesCanBeDeclined) {
    const std::vector<float> audio = tiktak::test::bandTrack(120.0, 8, 4, kOfflineRate);

    tt_offline_config cfg = offlineDefaults();
    cfg.find_downbeats = -1;

    Offline offline{cfg};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);

    EXPECT_GT(tt_offline_beat_count(offline.handle), 0u);
    EXPECT_EQ(tt_offline_beats_per_bar(offline.handle), 0);
    EXPECT_EQ(tt_offline_downbeat_count(offline.handle), 0u);
    EXPECT_EQ(tt_offline_downbeat_offset(offline.handle), -1);
}

TEST(OfflineApi, ZeroedConfigFallsBackToDefaults) {
    tt_offline_config cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.odf.sample_rate = kOfflineRate;

    Offline offline{cfg};
    ASSERT_NE(offline.handle, nullptr);

    const std::vector<float> audio = clickTrack(120.0, 15.0, kOfflineRate);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);
    EXPECT_NEAR(tt_offline_bpm(offline.handle), 120.0, 4.0);
}

TEST(OfflineApi, ResultsAreUnavailableUntilFinish) {
    const std::vector<float> audio = clickTrack(120.0, 15.0, kOfflineRate);

    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);

    // Reading before finishing must return nothing rather than a stale or
    // half-computed grid.
    EXPECT_DOUBLE_EQ(tt_offline_bpm(offline.handle), 0.0);
    EXPECT_EQ(tt_offline_beat_count(offline.handle), 0u);
    EXPECT_EQ(tt_offline_downbeat_offset(offline.handle), -1);

    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);
    EXPECT_GT(tt_offline_beat_count(offline.handle), 0u);

    // Feeding more invalidates the answer again.
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), 1024), TT_OK);
    EXPECT_EQ(tt_offline_beat_count(offline.handle), 0u);
}

TEST(OfflineApi, BeatCopyRespectsCapacity) {
    const std::vector<float> audio = clickTrack(120.0, 20.0, kOfflineRate);

    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);

    const std::size_t total = tt_offline_beat_count(offline.handle);
    ASSERT_GT(total, 5u);

    double few[5];
    EXPECT_EQ(tt_offline_beats(offline.handle, few, 5), 5u);

    std::vector<double> many(total + 10, -1.0);
    EXPECT_EQ(tt_offline_beats(offline.handle, many.data(), many.size()), total);
    EXPECT_DOUBLE_EQ(many[total], -1.0);   // nothing written past the end

    for (std::size_t i = 0; i < 5; ++i) EXPECT_DOUBLE_EQ(few[i], many[i]);
}

TEST(OfflineApi, AHintIsUsedButTheAudioIsStillMeasured) {
    const std::vector<float> audio = clickTrack(120.0, 20.0, kOfflineRate);

    tt_offline_config cfg = offlineDefaults();
    cfg.bpm_hint = 75.0;

    Offline offline{cfg};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);

    EXPECT_DOUBLE_EQ(tt_offline_bpm(offline.handle), 75.0);
    // The disagreement is what lets manual mode warn instead of tracking badly.
    EXPECT_NEAR(tt_offline_estimated_bpm(offline.handle), 120.0, 4.0);
}

TEST(OfflineApi, OffersAlternativeTempoReadings) {
    const std::vector<float> audio = clickTrack(120.0, 20.0, kOfflineRate);

    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);

    tt_tempo_candidate candidates[3];
    const std::size_t written = tt_offline_tempo_candidates(offline.handle, candidates, 3);
    ASSERT_EQ(written, 3u);

    EXPECT_DOUBLE_EQ(candidates[0].strength, 1.0);
    EXPECT_NEAR(candidates[0].bpm, tt_offline_bpm(offline.handle), 1e-9);
    EXPECT_GE(candidates[0].strength, candidates[1].strength);
    EXPECT_GE(candidates[1].strength, candidates[2].strength);
}

TEST(OfflineApi, ResetAllowsAnotherFile) {
    const std::vector<float> slow = clickTrack(90.0, 20.0, kOfflineRate);
    const std::vector<float> fast = clickTrack(140.0, 20.0, kOfflineRate);

    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);

    ASSERT_EQ(tt_offline_feed(offline.handle, slow.data(), slow.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);
    EXPECT_NEAR(tt_offline_bpm(offline.handle), 90.0, 4.0);

    tt_offline_reset(offline.handle);
    EXPECT_EQ(tt_offline_frame_count(offline.handle), 0u);
    EXPECT_DOUBLE_EQ(tt_offline_bpm(offline.handle), 0.0);

    ASSERT_EQ(tt_offline_feed(offline.handle, fast.data(), fast.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);
    EXPECT_NEAR(tt_offline_bpm(offline.handle), 140.0, 5.0);
}

TEST(OfflineApi, RejectsBadConfig) {
    tt_offline_config cfg = offlineDefaults();
    cfg.odf.sample_rate = 0.0;
    tt_status status = TT_OK;
    EXPECT_EQ(tt_offline_create(&cfg, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    cfg = offlineDefaults();
    cfg.min_bpm = 300.0;   // above max_bpm
    EXPECT_EQ(tt_offline_create(&cfg, nullptr), nullptr);

    EXPECT_EQ(tt_offline_create(nullptr, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);
}

TEST(OfflineApi, NullHandleIsHarmless) {
    double beats[4];
    tt_tempo_candidate candidates[2];

    EXPECT_EQ(tt_offline_feed(nullptr, nullptr, 0), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_offline_finish(nullptr), TT_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(tt_offline_bpm(nullptr), 0.0);
    EXPECT_DOUBLE_EQ(tt_offline_estimated_bpm(nullptr), 0.0);
    EXPECT_DOUBLE_EQ(tt_offline_confidence(nullptr), 0.0);
    EXPECT_EQ(tt_offline_beat_count(nullptr), 0u);
    EXPECT_EQ(tt_offline_beats(nullptr, beats, 4), 0u);
    EXPECT_EQ(tt_offline_tempo_candidates(nullptr, candidates, 2), 0u);
    EXPECT_EQ(tt_offline_frame_count(nullptr), 0u);
    EXPECT_EQ(tt_offline_beats_per_bar(nullptr), 0);
    EXPECT_EQ(tt_offline_downbeat_count(nullptr), 0u);
    EXPECT_EQ(tt_offline_downbeats(nullptr, beats, 4), 0u);
    EXPECT_EQ(tt_offline_downbeat_offset(nullptr), -1);
    EXPECT_DOUBLE_EQ(tt_offline_downbeat_strength(nullptr), 0.0);
    EXPECT_DOUBLE_EQ(tt_offline_downbeat_phase_margin(nullptr), 0.0);

    tt_offline_reset(nullptr);
    tt_offline_destroy(nullptr);
    tt_offline_config_defaults(nullptr, 48000.0);
}

TEST(OfflineApi, FeedRejectsANullBufferWithSamples) {
    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);

    EXPECT_EQ(tt_offline_feed(offline.handle, nullptr, 128), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_offline_feed(offline.handle, nullptr, 0), TT_OK);
}

/* ------------------------------------------------------------------ click -- */

namespace {

struct Click {
    explicit Click(const tt_click_config& cfg) {
        handle = tt_click_create(&cfg, &status);
    }
    ~Click() { tt_click_destroy(handle); }

    Click(const Click&) = delete;
    Click& operator=(const Click&) = delete;

    tt_click* handle = nullptr;
    tt_status status = TT_OK;
};

tt_click_config clickDefaults(double sample_rate = 48000.0) {
    tt_click_config cfg{};
    tt_click_config_defaults(&cfg, sample_rate);
    return cfg;
}

}  // namespace

TEST(ClickApi, DefaultsProduceAWorkingRenderer) {
    Click click{clickDefaults()};
    ASSERT_NE(click.handle, nullptr);
    EXPECT_EQ(click.status, TT_OK);

    EXPECT_EQ(tt_click_schedule(click.handle, 0.01, TT_BEAT_DOWNBEAT), 1);
    EXPECT_EQ(tt_click_pending(click.handle), 1u);

    // Shorter than the click, so it is still sounding at the end of the buffer.
    std::vector<float> out(2400, 0.0f);
    tt_click_mix(click.handle, 0.0, out.data(), out.size());

    EXPECT_EQ(tt_click_pending(click.handle), 0u);
    EXPECT_EQ(tt_click_active_voices(click.handle), 1u);

    double peak = 0.0;
    for (float v : out) peak = std::max(peak, std::fabs(static_cast<double>(v)));
    EXPECT_GT(peak, 0.1);
}

TEST(ClickApi, ZeroMeansDefaultForEveryField) {
    // A caller that memsets the struct and sets only the sample rate must get a
    // usable metronome, the same convention the rest of the API follows.
    tt_click_config cfg{};
    cfg.sample_rate = 48000.0;

    Click click{cfg};
    ASSERT_NE(click.handle, nullptr);

    tt_click_schedule(click.handle, 0.0, TT_BEAT_BEAT);
    std::vector<float> out(4800, 0.0f);
    tt_click_mix(click.handle, 0.0, out.data(), out.size());

    double peak = 0.0;
    for (float v : out) peak = std::max(peak, std::fabs(static_cast<double>(v)));
    EXPECT_GT(peak, 0.1);
}

TEST(ClickApi, RejectsAConfigItCannotHonour) {
    tt_click_config cfg = clickDefaults();
    cfg.sample_rate = 0.0;
    tt_status status = TT_OK;
    EXPECT_EQ(tt_click_create(&cfg, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    // A tone past Nyquist would come back as a lower one, so it is refused
    // rather than quietly mirrored.
    cfg = clickDefaults(8000.0);
    cfg.beat.frequency_hz = 5000.0;
    EXPECT_EQ(tt_click_create(&cfg, nullptr), nullptr);

    EXPECT_EQ(tt_click_create(nullptr, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);
}

TEST(ClickApi, RefusesABeatKindItDoesNotKnow) {
    Click click{clickDefaults()};
    ASSERT_NE(click.handle, nullptr);

    EXPECT_EQ(tt_click_schedule(click.handle, 0.1, -1), 0);
    EXPECT_EQ(tt_click_schedule(click.handle, 0.1, 99), 0);
    EXPECT_EQ(tt_click_pending(click.handle), 0u);
}

TEST(ClickApi, TakesTheSchedulersEventsDirectly) {
    // The two are meant to be wired together without the shell converting
    // anything: tt_event.time_sec and tt_event.kind go straight in.
    tt_scheduler_config sched_cfg;
    tt_scheduler_config_defaults(&sched_cfg);
    sched_cfg.bpm = 120.0;
    sched_cfg.channel_enabled[TT_CHANNEL_HAPTIC] = 0;
    sched_cfg.channel_enabled[TT_CHANNEL_VISUAL] = 0;

    tt_scheduler* scheduler = tt_scheduler_create(&sched_cfg, nullptr);
    ASSERT_NE(scheduler, nullptr);

    Click click{clickDefaults()};
    ASSERT_NE(click.handle, nullptr);

    tt_scheduler_start(scheduler, 1.0);

    std::vector<float> out(static_cast<std::size_t>(2.0 * 48000), 0.0f);
    tt_event events[32];

    for (std::size_t i = 0; i < out.size(); i += 256) {
        const std::size_t n = std::min<std::size_t>(256, out.size() - i);
        const double t = static_cast<double>(i) / 48000.0;

        const size_t count = tt_scheduler_pull(scheduler, t, events, 32, nullptr);
        for (size_t e = 0; e < count; ++e) {
            tt_click_schedule(click.handle, events[e].time_sec, events[e].kind);
        }
        tt_click_mix(click.handle, t, out.data() + i, n);
    }

    // Beats at 1.0 and 1.5, each landing on its own sample.
    for (double beat_sec : {1.0, 1.5}) {
        const auto at = static_cast<std::size_t>(beat_sec * 48000);
        EXPECT_NEAR(out[at], 0.0f, 1e-6f) << "beat at " << beat_sec << " starts from silence";
        EXPECT_GT(std::fabs(out[at + 1]), 1e-4f) << "beat at " << beat_sec;
        EXPECT_EQ(out[at - 1], 0.0f) << "nothing before the beat at " << beat_sec;
    }

    EXPECT_EQ(tt_click_dropped_late(click.handle), 0u);
    EXPECT_EQ(tt_click_dropped_overflow(click.handle), 0u);
    EXPECT_EQ(tt_click_discontinuities(click.handle), 0u);

    tt_scheduler_destroy(scheduler);
}

TEST(ClickApi, NullHandleIsHarmless) {
    float buffer[16] = {0.0f};

    EXPECT_EQ(tt_click_schedule(nullptr, 0.0, TT_BEAT_BEAT), 0);
    EXPECT_EQ(tt_click_pending(nullptr), 0u);
    EXPECT_EQ(tt_click_active_voices(nullptr), 0u);
    EXPECT_EQ(tt_click_dropped_late(nullptr), 0u);
    EXPECT_EQ(tt_click_dropped_overflow(nullptr), 0u);
    EXPECT_EQ(tt_click_stolen(nullptr), 0u);
    EXPECT_EQ(tt_click_discontinuities(nullptr), 0u);

    tt_click_mix(nullptr, 0.0, buffer, 16);
    tt_click_reset(nullptr);
    tt_click_destroy(nullptr);
    tt_click_config_defaults(nullptr, 48000.0);
}

/* ------------------------------------------------------------- grid cache -- */

TEST(GridApi, SavesAndRestoresAnAnalysisAcrossHandles) {
    const std::vector<float> audio = clickTrack(120.0, 10.0, kOfflineRate);

    Offline analysed{offlineDefaults()};
    ASSERT_NE(analysed.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(analysed.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(analysed.handle), TT_OK);

    const size_t size = tt_offline_grid_size(analysed.handle);
    ASSERT_GT(size, 0u);
    std::vector<unsigned char> blob(size);
    ASSERT_EQ(tt_offline_grid_serialize(analysed.handle, blob.data(), blob.size()), size);

    // A fresh handle with the same config, no audio ever fed — the cache-hit
    // path a shell takes on the second import of the same track.
    Offline restored{offlineDefaults()};
    ASSERT_NE(restored.handle, nullptr);
    ASSERT_EQ(tt_offline_grid_restore(restored.handle, blob.data(), blob.size()), TT_OK);

    EXPECT_EQ(readBeats(restored.handle), readBeats(analysed.handle));
    EXPECT_EQ(tt_offline_bpm(restored.handle), tt_offline_bpm(analysed.handle));
    EXPECT_EQ(tt_offline_confidence(restored.handle),
              tt_offline_confidence(analysed.handle));
    EXPECT_EQ(tt_offline_estimated_bpm(restored.handle),
              tt_offline_estimated_bpm(analysed.handle));
}

TEST(GridApi, NothingToSaveBeforeFinish) {
    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);

    unsigned char buffer[256];
    EXPECT_EQ(tt_offline_grid_size(offline.handle), 0u);
    EXPECT_EQ(tt_offline_grid_serialize(offline.handle, buffer, sizeof(buffer)), 0u);
}

TEST(GridApi, SerializeRefusesATooSmallBuffer) {
    const std::vector<float> audio = clickTrack(120.0, 10.0, kOfflineRate);

    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(offline.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(offline.handle), TT_OK);

    const size_t size = tt_offline_grid_size(offline.handle);
    ASSERT_GT(size, 1u);
    std::vector<unsigned char> blob(size - 1);
    EXPECT_EQ(tt_offline_grid_serialize(offline.handle, blob.data(), blob.size()), 0u);
}

TEST(GridApi, RestoreRefusesAGridFromAnotherConfig) {
    const std::vector<float> audio = clickTrack(120.0, 10.0, kOfflineRate);

    Offline analysed{offlineDefaults()};
    ASSERT_NE(analysed.handle, nullptr);
    ASSERT_EQ(tt_offline_feed(analysed.handle, audio.data(), audio.size()), TT_OK);
    ASSERT_EQ(tt_offline_finish(analysed.handle), TT_OK);

    std::vector<unsigned char> blob(tt_offline_grid_size(analysed.handle));
    ASSERT_EQ(tt_offline_grid_serialize(analysed.handle, blob.data(), blob.size()),
              blob.size());

    tt_offline_config hinted = offlineDefaults();
    hinted.bpm_hint = 120.0;
    Offline other{hinted};
    ASSERT_NE(other.handle, nullptr);

    EXPECT_EQ(tt_offline_grid_restore(other.handle, blob.data(), blob.size()),
              TT_ERR_UNSUPPORTED);
    // The refusal must leave the handle empty, not half-restored.
    EXPECT_EQ(tt_offline_beat_count(other.handle), 0u);
}

TEST(GridApi, RestoreRefusesGarbage) {
    Offline offline{offlineDefaults()};
    ASSERT_NE(offline.handle, nullptr);

    const unsigned char noise[64] = {0};
    EXPECT_EQ(tt_offline_grid_restore(offline.handle, noise, sizeof(noise)),
              TT_ERR_UNSUPPORTED);
    EXPECT_EQ(tt_offline_beat_count(offline.handle), 0u);
}

TEST(GridApi, KeyMatchesTheKnownSha256TestVector) {
    char key[TT_GRID_KEY_HEX + 1];
    ASSERT_EQ(tt_grid_key("abc", 3, key, sizeof(key)), TT_OK);
    EXPECT_EQ(std::string(key),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(GridApi, KeyRejectsATooSmallBufferInsteadOfTruncating) {
    char key[TT_GRID_KEY_HEX];  // one byte short of key + terminator
    EXPECT_EQ(tt_grid_key("abc", 3, key, sizeof(key)), TT_ERR_INVALID_ARG);
}

TEST(GridApi, NullHandleIsHarmless) {
    unsigned char buffer[64] = {0};
    char key[TT_GRID_KEY_HEX + 1];

    EXPECT_EQ(tt_offline_grid_size(nullptr), 0u);
    EXPECT_EQ(tt_offline_grid_serialize(nullptr, buffer, sizeof(buffer)), 0u);
    EXPECT_EQ(tt_offline_grid_restore(nullptr, buffer, sizeof(buffer)),
              TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_grid_key(nullptr, 3, key, sizeof(key)), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_grid_key(nullptr, 0, key, sizeof(key)), TT_OK);
    EXPECT_EQ(tt_grid_key("abc", 3, nullptr, 65), TT_ERR_INVALID_ARG);
}

/* ----------------------------------------------------------------- player -- */

namespace {

struct Player {
    explicit Player(const tt_player_config& cfg) {
        handle = tt_player_create(&cfg, &status);
    }
    ~Player() { tt_player_destroy(handle); }
    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    tt_player* handle = nullptr;
    tt_status status = TT_OK;
};

}  // namespace

TEST(PlayerApi, PlaysATrackWithClicksOnItsGrid) {
    tt_player_config cfg;
    tt_player_config_defaults(&cfg, 48000.0);
    EXPECT_EQ(cfg.accent_downbeats, 1);
    cfg.count_in_beats = 2;

    Player player{cfg};
    ASSERT_NE(player.handle, nullptr);

    const std::vector<float> track(48000 * 4, 0.0f);
    const double grid[] = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0};
    ASSERT_EQ(tt_player_set_track(player.handle, track.data(), track.size()), TT_OK);
    ASSERT_EQ(tt_player_set_grid(player.handle, grid, 6), TT_OK);
    ASSERT_EQ(tt_player_start(player.handle, 0.0, 0), TT_OK);
    EXPECT_EQ(tt_player_running(player.handle), 1);

    float buffer[512];
    double energy = 0.0;
    // 400 buffers ≈ 4.3 s: past the last grid beat (timeline 3.5 s — one
    // second of count-in plus the 2.5 s from entry to the final beat).
    for (int b = 0; b < 400; ++b) {
        std::memset(buffer, 0, sizeof(buffer));
        tt_player_process(player.handle, b * 512 / 48000.0, buffer, 512,
                          nullptr, 0, nullptr);
        for (float s : buffer) energy += static_cast<double>(s) * s;
    }
    EXPECT_GT(energy, 0.0);  // the clicks are audible over a silent track

    tt_player_stats stats;
    tt_player_stats_get(player.handle, &stats);
    EXPECT_EQ(stats.beats, 8u);  // 2 count-in + 6 grid beats
    EXPECT_EQ(stats.clean, 1);
}

TEST(PlayerApi, CanKeepEveryBeatEvenWhenTheAnalysisWithholdsItsAccent) {
    tt_player_config cfg;
    tt_player_config_defaults(&cfg, 48000.0);
    cfg.accent_downbeats = 0;
    cfg.channel_enabled[TT_CHANNEL_HAPTIC] = 1;

    Player player{cfg};
    ASSERT_NE(player.handle, nullptr);

    const std::vector<float> track(48000 * 3, 0.0f);
    const double grid[] = {0.0, 0.5, 1.0, 1.5, 2.0, 2.5};
    ASSERT_EQ(tt_player_set_track(player.handle, track.data(), track.size()), TT_OK);
    ASSERT_EQ(tt_player_set_grid(player.handle, grid, 6), TT_OK);
    ASSERT_EQ(tt_player_start(player.handle, 0.0, 0), TT_OK);

    std::size_t seen = 0;
    for (int b = 0; b < 250; ++b) {
        float buffer[512] = {0.0f};
        tt_event cues[8];
        std::size_t count = 0;
        tt_player_process(player.handle, b * 512 / 48000.0, buffer, 512,
                          cues, 8, &count);
        for (std::size_t i = 0; i < count; ++i) {
            EXPECT_EQ(cues[i].kind, TT_BEAT_BEAT);
            ++seen;
        }
    }
    EXPECT_GE(seen, 4u);
}

TEST(PlayerApi, RejectsWhatTheCoreRejects) {
    tt_player_config cfg;
    tt_player_config_defaults(&cfg, 48000.0);
    cfg.click.sample_rate = 44100.0;  // clock mismatch with the track
    tt_status status = TT_OK;
    EXPECT_EQ(tt_player_create(&cfg, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    tt_player_config good;
    tt_player_config_defaults(&good, 48000.0);
    Player player{good};
    ASSERT_NE(player.handle, nullptr);

    EXPECT_EQ(tt_player_start(player.handle, 0.0, 0), TT_ERR_INVALID_ARG);  // no track
    const std::vector<float> track(48000, 0.0f);
    ASSERT_EQ(tt_player_set_track(player.handle, track.data(), track.size()), TT_OK);
    const double grid[] = {0.0, 0.5, 1.0, 1.5};
    ASSERT_EQ(tt_player_set_grid(player.handle, grid, 4), TT_OK);
    EXPECT_EQ(tt_player_set_loop(player.handle, 1, 1), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_player_start(player.handle, 0.0, 7), TT_ERR_INVALID_ARG);
}

TEST(PlayerApi, NullHandleIsHarmless) {
    float buffer[16] = {0.0f};
    size_t cue_count = 7;

    EXPECT_EQ(tt_player_set_track(nullptr, nullptr, 0), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_player_set_grid(nullptr, nullptr, 0), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_player_set_loop(nullptr, 0, 1), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_player_start(nullptr, 0.0, 0), TT_ERR_INVALID_ARG);
    EXPECT_EQ(tt_player_running(nullptr), 0);
    EXPECT_DOUBLE_EQ(tt_player_position_sec(nullptr), 0.0);

    tt_player_process(nullptr, 0.0, buffer, 16, nullptr, 0, &cue_count);
    EXPECT_EQ(cue_count, 0u);

    tt_player_stats stats;
    tt_player_stats_get(nullptr, &stats);
    EXPECT_EQ(stats.clean, 0);

    tt_player_stop(nullptr);
    tt_player_silence(nullptr);
    tt_player_clear_loop(nullptr);
    tt_player_destroy(nullptr);
    tt_player_config_defaults(nullptr, 48000.0);
}

/* ------------------------------------------------------------ live input -- */

namespace {

struct Live {
    explicit Live(const tt_live_config& cfg) { handle = tt_live_create(&cfg, &status); }
    ~Live() { tt_live_destroy(handle); }
    Live(const Live&) = delete;
    Live& operator=(const Live&) = delete;

    tt_live* handle = nullptr;
    tt_status status = TT_OK;
};

}  // namespace

TEST(LiveApi, TracksACaptureStreamAndHandsOutBeats) {
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    Live live{cfg};
    ASSERT_NE(live.handle, nullptr) << tt_status_string(live.status);

    const auto audio = tiktak::test::clickTrack(120.0, 14.0, 48000.0, 1.0);

    constexpr std::size_t kBlock = 512;
    std::vector<double> beats;
    double time = 0.0;
    for (std::size_t i = 0; i + kBlock <= audio.size(); i += kBlock) {
        tt_live_process(live.handle, time, audio.data() + i, kBlock);
        time += static_cast<double>(kBlock) / 48000.0;

        double beat = 0.0;
        while (tt_live_take_beat(live.handle, time, 0.05, &beat)) beats.push_back(beat);
    }

    tt_live_estimate estimate;
    tt_live_estimate_get(live.handle, time, &estimate);
    EXPECT_NEAR(estimate.bpm, 120.0, 4.0);
    EXPECT_GT(estimate.confidence, 0.4);

    tt_live_stats stats;
    tt_live_stats_get(live.handle, &stats);
    EXPECT_EQ(stats.beats, beats.size());
    EXPECT_GT(stats.frames, 0u);
    EXPECT_EQ(stats.gated, 0u);            // nothing was declared as our own
    EXPECT_EQ(stats.discontinuities, 0u);
    ASSERT_GT(beats.size(), 14u);

    // Every beat handed out after the tracker locked is one of the track's own.
    for (std::size_t i = beats.size() / 2; i < beats.size(); ++i) {
        const double since = beats[i] - 1.0;
        EXPECT_LT(std::fabs(since - std::round(since / 0.5) * 0.5), 0.04) << "beat " << i;
    }
}

TEST(LiveApi, GatingIsWhatKeepsItFromTrackingItself) {
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    Live live{cfg};
    ASSERT_NE(live.handle, nullptr);

    const auto own_click = tiktak::test::clickTrack(120.0, 12.0, 48000.0, 1.0);

    constexpr std::size_t kBlock = 512;
    double time = 0.0;
    for (std::size_t i = 0; i + kBlock <= own_click.size(); i += kBlock) {
        const double end = time + static_cast<double>(kBlock) / 48000.0;
        for (double beat = 1.0; beat < 12.0; beat += 0.5) {
            if (beat >= time && beat < end) tt_live_gate_click(live.handle, beat);
        }
        tt_live_process(live.handle, time, own_click.data() + i, kBlock);
        time = end;
    }

    tt_live_estimate estimate;
    tt_live_estimate_get(live.handle, time, &estimate);
    EXPECT_LT(estimate.confidence, 0.25);

    tt_live_stats stats;
    tt_live_stats_get(live.handle, &stats);
    EXPECT_GT(stats.gated, 0u);
    EXPECT_EQ(stats.beats, 0u);
}

TEST(LiveApi, SeedingAndResetting) {
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    Live live{cfg};
    ASSERT_NE(live.handle, nullptr);

    tt_live_seed_tempo(live.handle, 96.0, 0.0);  // 0 -> the default spread
    tt_live_estimate estimate;
    tt_live_estimate_get(live.handle, 0.0, &estimate);
    EXPECT_NEAR(estimate.bpm, 96.0, 3.0);

    const auto audio = tiktak::test::clickTrack(96.0, 4.0, 48000.0, 0.5);
    tt_live_process(live.handle, 0.0, audio.data(), audio.size());

    tt_live_reset(live.handle);
    tt_live_stats stats;
    tt_live_stats_get(live.handle, &stats);
    EXPECT_EQ(stats.frames, 0u);
}

TEST(LiveApi, TheOctaveControlCrossesTheBoundary) {
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    Live live{cfg};
    ASSERT_NE(live.handle, nullptr);

    // Nothing to move yet, and the shell is told so rather than left to assume
    // the press landed.
    EXPECT_EQ(tt_live_set_octave_offset(live.handle, 1), 0);
    EXPECT_EQ(tt_live_octave_offset(live.handle), 0);

    const auto audio = tiktak::test::clickTrack(100.0, 20.0, 48000.0, 0.5);
    tt_live_process(live.handle, 0.0, audio.data(), audio.size());

    ASSERT_EQ(tt_live_set_octave_offset(live.handle, -1), 1);
    EXPECT_EQ(tt_live_octave_offset(live.handle), -1);

    tt_live_estimate estimate;
    tt_live_estimate_get(live.handle, 20.0, &estimate);
    EXPECT_NEAR(estimate.bpm, 50.0, 10.0);

    // A reset forgets audio, not the user.
    tt_live_reset(live.handle);
    EXPECT_EQ(tt_live_octave_offset(live.handle), -1);
}

TEST(LiveApi, TheUsersMeterCrossesTheBoundary) {
    // Only the manual half is reachable from C: the automatic one reads the
    // model's downbeat channel, and the C surface feeds audio rather than
    // activations. That half is covered in test_bar.cpp.
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    EXPECT_EQ(cfg.bar_tracking, 0) << "every published live number was measured "
                                      "with this off; the default has to stay there";
    Live live{cfg};
    ASSERT_NE(live.handle, nullptr);

    EXPECT_EQ(tt_live_beats_per_bar(live.handle), 0);
    EXPECT_EQ(tt_live_bar_position(live.handle), -1);
    EXPECT_EQ(tt_live_meter_is_manual(live.handle), 0);

    const auto audio = tiktak::test::clickTrack(120.0, 20.0, 48000.0, 0.5);
    tt_live_process(live.handle, 0.0, audio.data(), audio.size());
    double beat = 0.0;
    while (tt_live_take_beat(live.handle, 20.0, 0.05, &beat)) {}

    tt_live_set_meter(live.handle, 4, 0);
    EXPECT_EQ(tt_live_meter_is_manual(live.handle), 1);
    EXPECT_EQ(tt_live_beats_per_bar(live.handle), 4);
    EXPECT_EQ(tt_live_meter_confident(live.handle), 1);

    tt_live_set_meter(live.handle, 0, 0);
    EXPECT_EQ(tt_live_meter_is_manual(live.handle), 0);
    EXPECT_EQ(tt_live_beats_per_bar(live.handle), 0);
}

TEST(LiveApi, RejectsWhatTheCoreRejects) {
    tt_status status = TT_OK;
    EXPECT_EQ(tt_live_create(nullptr, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    cfg.max_bpm = 30.0;  // below the minimum
    EXPECT_EQ(tt_live_create(&cfg, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);
}

TEST(LiveApi, NullHandleIsHarmless) {
    double beat = 0.0;
    tt_live_process(nullptr, 0.0, nullptr, 0);
    tt_live_gate_click(nullptr, 1.0);
    tt_live_seed_tempo(nullptr, 120.0, 0.05);
    tt_live_set_manual_tempo(nullptr, 120.0);
    EXPECT_EQ(tt_live_set_octave_offset(nullptr, 1), 0);
    EXPECT_EQ(tt_live_octave_offset(nullptr), 0);
    tt_live_set_meter(nullptr, 4, 0);
    EXPECT_EQ(tt_live_beats_per_bar(nullptr), 0);
    EXPECT_EQ(tt_live_bar_position(nullptr), -1);
    EXPECT_EQ(tt_live_meter_confident(nullptr), 0);
    EXPECT_EQ(tt_live_meter_is_manual(nullptr), 0);
    tt_live_reset(nullptr);
    EXPECT_EQ(tt_live_take_beat(nullptr, 0.0, 0.1, &beat), 0);
    EXPECT_EQ(tt_live_manual_tempo(nullptr), 0.0);
    EXPECT_EQ(tt_live_waiting(nullptr), 0);
    EXPECT_EQ(tt_live_sync_strength(nullptr), 0.0);

    tt_live_estimate estimate;
    tt_live_estimate_get(nullptr, 0.0, &estimate);
    EXPECT_EQ(estimate.bpm, 0.0);

    tt_live_stats stats;
    tt_live_stats_get(nullptr, &stats);
    EXPECT_EQ(stats.frames, 0u);

    tt_live_config_defaults(nullptr, 48000.0);
    tt_live_estimate_get(nullptr, 0.0, nullptr);
    tt_live_stats_get(nullptr, nullptr);
    EXPECT_EQ(tt_live_model_count(nullptr), 0u);
    tt_live_destroy(nullptr);
}

namespace {

// A BeatNet weight file with made-up parameters, in the layout
// models/export_beatnet.py writes: "TTBN", version 1, then the shapes
// (features 272, conv channels 2, kernel 10, hidden 150, layers 2, classes 3),
// then 402,325 little-endian floats — 1,609,332 bytes, the size of the real
// checkpoints. Spelled out rather than taken from the core's headers because
// this file sees the API only as a shell does. What is tested is the wiring,
// which made-up weights exercise as well as real ones.
std::vector<unsigned char> stubBeatNetFile() {
    constexpr std::uint32_t kHeader[7] = {1, 272, 2, 10, 150, 2, 3};
    constexpr std::size_t kParameters = 402325;
    constexpr std::size_t kHeaderBytes = 4 + 7 * 4;
    std::vector<unsigned char> out(kHeaderBytes + kParameters * 4);
    std::memcpy(out.data(), "TTBN", 4);
    const auto put = [&out](std::size_t at, std::uint32_t value) {
        for (std::size_t b = 0; b < 4; ++b) {
            out[at + b] = static_cast<unsigned char>((value >> (8 * b)) & 0xFF);
        }
    };
    for (std::size_t i = 0; i < 7; ++i) put(4 + 4 * i, kHeader[i]);
    for (std::size_t i = 0; i < kParameters; ++i) {
        const float value = 0.05f * static_cast<float>(std::sin(0.7 * static_cast<double>(i)));
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        put(kHeaderBytes + 4 * i, bits);
    }
    return out;
}

}  // namespace

TEST(LiveApi, TheLearnedFrontEndCrossesTheBoundary) {
    // Every BeatNet number the research quotes was measured on this front end,
    // and before this entry point a shell on the C API could only build
    // spectral flux.
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);

    // Copied in: the caller's buffer is gone before the first sample arrives.
    tt_status status = TT_ERR_UNSUPPORTED;
    tt_live* live = nullptr;
    {
        const std::vector<unsigned char> blob = stubBeatNetFile();
        const void* files[] = {blob.data()};
        const size_t sizes[] = {blob.size()};
        live = tt_live_create_with_models(&cfg, files, sizes, 1, &status);
    }
    ASSERT_NE(live, nullptr) << tt_status_string(status);
    EXPECT_EQ(status, TT_OK);
    EXPECT_EQ(tt_live_model_count(live), 1u);

    const auto audio = tiktak::test::clickTrack(120.0, 4.0, 48000.0, 0.5);
    constexpr std::size_t kBlock = 512;
    double time = 0.0;
    for (std::size_t i = 0; i + kBlock <= audio.size(); i += kBlock) {
        tt_live_process(live, time, audio.data() + i, kBlock);
        time += static_cast<double>(kBlock) / 48000.0;
    }
    tt_live_stats stats;
    tt_live_stats_get(live, &stats);
    // Fifty frames a second, the model's rate, not the ODF's.
    EXPECT_NEAR(static_cast<double>(stats.frames), 200.0, 4.0);
    tt_live_destroy(live);

    Live flux{cfg};
    EXPECT_EQ(tt_live_model_count(flux.handle), 0u) << "the default did not move";
}

TEST(LiveApi, SeveralFilesAreOneEnsemble) {
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    const std::vector<unsigned char> blob = stubBeatNetFile();
    const void* files[] = {blob.data(), blob.data(), blob.data()};
    const size_t sizes[] = {blob.size(), blob.size(), blob.size()};

    tt_status status = TT_ERR_UNSUPPORTED;
    tt_live* live = tt_live_create_with_models(&cfg, files, sizes, 3, &status);
    ASSERT_NE(live, nullptr) << tt_status_string(status);
    EXPECT_EQ(tt_live_model_count(live), 3u);
    tt_live_destroy(live);
}

TEST(LiveApi, AModelThatDoesNotLoadCreatesNothing) {
    // All or none: a shell that asked for the model and silently got spectral
    // flux would be running the weaker path believing it ran the other.
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    const std::vector<unsigned char> blob = stubBeatNetFile();
    const std::vector<unsigned char> truncated(blob.begin(), blob.end() - 4);

    const auto refused = [&cfg](const void* const* files, const size_t* sizes,
                                size_t count) {
        tt_status status = TT_OK;
        tt_live* live = tt_live_create_with_models(&cfg, files, sizes, count, &status);
        const bool ok = live == nullptr && status == TT_ERR_INVALID_ARG;
        tt_live_destroy(live);
        return ok;
    };

    const void* short_file[] = {truncated.data()};
    const size_t short_size[] = {truncated.size()};
    EXPECT_TRUE(refused(short_file, short_size, 1));

    const void* mixed[] = {blob.data(), truncated.data()};
    const size_t mixed_sizes[] = {blob.size(), truncated.size()};
    EXPECT_TRUE(refused(mixed, mixed_sizes, 2)) << "one bad checkpoint refuses the ensemble";

    const void* with_null[] = {blob.data(), nullptr};
    const size_t null_sizes[] = {blob.size(), blob.size()};
    EXPECT_TRUE(refused(with_null, null_sizes, 2));

    const void* files[] = {blob.data()};
    const size_t sizes[] = {blob.size()};
    EXPECT_TRUE(refused(files, sizes, 0));
    EXPECT_TRUE(refused(nullptr, sizes, 1));
    EXPECT_TRUE(refused(files, nullptr, 1));

    tt_status status = TT_OK;
    EXPECT_EQ(tt_live_create_with_models(nullptr, files, sizes, 1, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);
}

TEST(LiveApi, ManualModeWaitsForTheRoomAndThenKeepsTheUsersTempo) {
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    Live live{cfg};
    ASSERT_NE(live.handle, nullptr) << tt_status_string(live.status);

    tt_live_set_manual_tempo(live.handle, 120.0);
    EXPECT_EQ(tt_live_manual_tempo(live.handle), 120.0);
    EXPECT_EQ(tt_live_waiting(live.handle), 1);

    constexpr std::size_t kBlock = 512;
    constexpr double kRate = 48000.0;

    // Four seconds of an empty room: the tempo is known and the metronome is
    // still deliberately silent, because the phase is not.
    const std::vector<float> quiet(static_cast<std::size_t>(4.0 * kRate), 0.0f);
    double time = 0.0;
    double beat = 0.0;
    for (std::size_t i = 0; i + kBlock <= quiet.size(); i += kBlock) {
        tt_live_process(live.handle, time, quiet.data() + i, kBlock);
        time += static_cast<double>(kBlock) / kRate;
        EXPECT_EQ(tt_live_take_beat(live.handle, time, 0.05, &beat), 0);
    }
    EXPECT_EQ(tt_live_waiting(live.handle), 1);
    EXPECT_EQ(tt_live_sync_strength(live.handle), 0.0);

    // Then a band, coming in off any round number of beats. The click falls in
    // on their phase and clicks at the tempo it was given.
    const auto room = tiktak::test::clickTrack(120.0, 16.0, kRate, 1.17);
    std::vector<double> beats;
    for (std::size_t i = 0; i + kBlock <= room.size(); i += kBlock) {
        tt_live_process(live.handle, time, room.data() + i, kBlock);
        time += static_cast<double>(kBlock) / kRate;
        while (tt_live_take_beat(live.handle, time, 0.05, &beat)) beats.push_back(beat);
    }

    EXPECT_EQ(tt_live_waiting(live.handle), 0);
    EXPECT_GT(tt_live_sync_strength(live.handle), 0.5);

    tt_live_estimate estimate;
    tt_live_estimate_get(live.handle, time, &estimate);
    EXPECT_NEAR(estimate.bpm, 120.0, 1e-9);

    ASSERT_GT(beats.size(), 20u);
    for (std::size_t i = 1; i < beats.size(); ++i) {
        EXPECT_NEAR(beats[i] - beats[i - 1], 0.5, 0.03) << "beat " << i;
    }
    for (std::size_t i = beats.size() / 2; i < beats.size(); ++i) {
        const double since = beats[i] - 1.17;
        EXPECT_LT(std::fabs(since - std::round(since / 0.5) * 0.5), 0.05) << "beat " << i;
    }

    // A reset forgets the room. It does not forget the number that was typed.
    tt_live_reset(live.handle);
    EXPECT_EQ(tt_live_manual_tempo(live.handle), 120.0);
    EXPECT_EQ(tt_live_waiting(live.handle), 1);
}

// --------------------------------------------------------- Beat This! Live --

namespace {

// The shell's network, as a C function: stateless, so how frames are grouped
// into calls cannot change what it answers, and with logits that depend on
// each frame's own features, so a frame read from the wrong place would show.
struct FakeStep {
    std::vector<int64_t> positions;
    std::vector<size_t> sizes;
    int64_t fail_at = -1;
};

int fakeStep(void* context, const float* spectrogram, size_t frames, size_t mels,
             int64_t position, float* beat_logits, float* downbeat_logits) {
    auto* self = static_cast<FakeStep*>(context);
    if (self->fail_at >= 0 && position >= self->fail_at) return 0;
    self->positions.push_back(position);
    self->sizes.push_back(frames);
    for (size_t f = 0; f < frames; ++f) {
        double sum = 0.0;
        for (size_t m = 0; m < mels; ++m) sum += spectrogram[f * mels + m];
        beat_logits[f] = static_cast<float>(sum / static_cast<double>(mels) - 2.0);
        downbeat_logits[f] = static_cast<float>(-sum / static_cast<double>(mels));
    }
    return 1;
}

struct Observed {
    double time;
    double beat;
    double downbeat;
};

void keep(void* context, double time, double beat, double downbeat) {
    static_cast<std::vector<Observed>*>(context)->push_back({time, beat, downbeat});
}

struct FrontHandle {
    tt_beat_this_live* ptr = nullptr;
    ~FrontHandle() { tt_beat_this_live_destroy(ptr); }
};

struct LiveHandle {
    tt_live* ptr = nullptr;
    ~LiveHandle() { tt_live_destroy(ptr); }
};

}  // namespace

TEST(BeatThisLiveApi, DefaultsToFourFramesACallAndTheLiveCheckpointsShift) {
    tt_beat_this_live_config cfg;
    tt_beat_this_live_config_defaults(&cfg, 48000.0);
    EXPECT_EQ(cfg.sample_rate, 48000.0);
    EXPECT_EQ(cfg.chunk_frames, 4);
    EXPECT_EQ(cfg.label_shift, 1);
}

TEST(BeatThisLiveApi, RefusesWhatItCannotRun) {
    FakeStep step;
    const auto refused = [&step](tt_beat_this_live_config cfg, bool with_step = true) {
        tt_status status = TT_OK;
        tt_beat_this_live* front =
            tt_beat_this_live_create(&cfg, with_step ? &fakeStep : nullptr, &step, &status);
        tt_beat_this_live_destroy(front);
        return front == nullptr && status == TT_ERR_INVALID_ARG;
    };
    tt_beat_this_live_config good;
    tt_beat_this_live_config_defaults(&good, 48000.0);
    EXPECT_TRUE(refused(good, false));

    for (const double rate : {0.0, -48000.0, 48000.5, 47999.0, std::nan("")}) {
        tt_beat_this_live_config cfg = good;
        cfg.sample_rate = rate;
        EXPECT_TRUE(refused(cfg)) << rate;
    }
    for (const int chunk : {-1, TT_BEAT_THIS_LIVE_MAX_CHUNK + 1}) {
        tt_beat_this_live_config cfg = good;
        cfg.chunk_frames = chunk;
        EXPECT_TRUE(refused(cfg)) << chunk;
    }
    tt_beat_this_live_config negative_shift = good;
    negative_shift.label_shift = -1;
    EXPECT_TRUE(refused(negative_shift));

    tt_status status = TT_ERR_UNSUPPORTED;
    EXPECT_EQ(tt_beat_this_live_create(nullptr, &fakeStep, &step, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);

    // Every usual capture rate, and zeros meaning the defaults.
    for (const double rate : {8000.0, 16000.0, 22050.0, 44100.0, 48000.0, 96000.0, 192000.0}) {
        tt_beat_this_live_config cfg = {rate, 0, 0};
        FrontHandle front;
        front.ptr = tt_beat_this_live_create(&cfg, &fakeStep, &step, &status);
        EXPECT_NE(front.ptr, nullptr) << rate;
        EXPECT_EQ(status, TT_OK) << rate;
    }
}

// Four frames a call by default, positions counted from zero, and every frame
// stamped at the stream's start plus its own index plus the label shift.
TEST(BeatThisLiveApi, RunsTheNetworkFourFramesAtATimeOnTheCaptureClock) {
    const auto audio = tiktak::test::clickTrack(120.0, 2.0, 48000.0);
    FakeStep step;
    tt_beat_this_live_config cfg;
    tt_beat_this_live_config_defaults(&cfg, 48000.0);
    FrontHandle front;
    front.ptr = tt_beat_this_live_create(&cfg, &fakeStep, &step, nullptr);
    ASSERT_NE(front.ptr, nullptr);

    std::vector<Observed> got;
    const double start = 7.25;
    for (size_t i = 0; i < audio.size(); i += 480) {
        const size_t n = std::min<size_t>(480, audio.size() - i);
        ASSERT_EQ(tt_beat_this_live_process(front.ptr, start + static_cast<double>(i) / 48000.0,
                                            audio.data() + i, n, &keep, &got),
                  1);
    }
    ASSERT_GT(got.size(), 80u);
    EXPECT_EQ(got.size() % 4, 0u);
    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_DOUBLE_EQ(got[i].time, start + static_cast<double>(i + 1) / 50.0) << i;
        EXPECT_GT(got[i].beat, 0.0);
        EXPECT_LT(got[i].beat, 1.0);
    }
    for (size_t i = 0; i < step.sizes.size(); ++i) {
        EXPECT_EQ(step.sizes[i], 4u);
        EXPECT_EQ(step.positions[i], static_cast<int64_t>(4 * i));
    }
    EXPECT_EQ(tt_beat_this_live_position(front.ptr), static_cast<int64_t>(got.size()));
    EXPECT_GT(tt_beat_this_live_latency_sec(front.ptr), 0.023);
    EXPECT_LT(tt_beat_this_live_latency_sec(front.ptr), 0.025);
}

// A network that fails takes the stream with it: the call says so, and the
// next one starts at position zero, which tells the shell's network to start
// again from zero state.
TEST(BeatThisLiveApi, AFailedStepStartsTheStreamAgain) {
    const auto audio = tiktak::test::clickTrack(100.0, 1.0, 44100.0);
    FakeStep step;
    step.fail_at = 8;
    tt_beat_this_live_config cfg;
    tt_beat_this_live_config_defaults(&cfg, 44100.0);
    FrontHandle front;
    front.ptr = tt_beat_this_live_create(&cfg, &fakeStep, &step, nullptr);
    ASSERT_NE(front.ptr, nullptr);

    std::vector<Observed> got;
    EXPECT_EQ(tt_beat_this_live_process(front.ptr, 0.0, audio.data(), audio.size(), &keep, &got),
              0);
    EXPECT_EQ(got.size(), 8u);
    EXPECT_EQ(tt_beat_this_live_position(front.ptr), 0);

    step.fail_at = -1;
    step.positions.clear();
    EXPECT_EQ(tt_beat_this_live_process(front.ptr, 5.0, audio.data(), audio.size(), &keep, &got),
              1);
    ASSERT_FALSE(step.positions.empty());
    EXPECT_EQ(step.positions.front(), 0);
    EXPECT_DOUBLE_EQ(got[8].time, 5.0 + 1.0 / 50.0);
}

// One evidence stream per tracker. A tracker made for observations ignores
// captured audio, and an ordinary one ignores observations, so a shell that
// wires both up by mistake gets one clock and one scale, not two.
TEST(BeatThisLiveApi, ObservationsAndCapturedAudioNeverMix) {
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, 48000.0);
    const auto audio = tiktak::test::clickTrack(120.0, 2.0, 48000.0);

    LiveHandle observed;
    tt_status status = TT_ERR_UNSUPPORTED;
    observed.ptr = tt_live_create_for_beat_this_live(&cfg, &status);
    ASSERT_NE(observed.ptr, nullptr);
    EXPECT_EQ(status, TT_OK);
    tt_live_process(observed.ptr, 0.0, audio.data(), audio.size());
    tt_live_stats stats;
    tt_live_stats_get(observed.ptr, &stats);
    EXPECT_EQ(stats.frames, 0u);
    tt_live_observe(observed.ptr, 0.02, 0.9, 0.1);
    tt_live_stats_get(observed.ptr, &stats);
    EXPECT_EQ(stats.frames, 1u);

    LiveHandle plain;
    plain.ptr = tt_live_create(&cfg, nullptr);
    ASSERT_NE(plain.ptr, nullptr);
    tt_live_observe(plain.ptr, 0.02, 0.9, 0.1);
    tt_live_stats_get(plain.ptr, &stats);
    EXPECT_EQ(stats.frames, 0u);

    EXPECT_EQ(tt_live_create_for_beat_this_live(nullptr, &status), nullptr);
    EXPECT_EQ(status, TT_ERR_INVALID_ARG);
    tt_live_observe(nullptr, 0.0, 0.5, 0.5);
    EXPECT_EQ(tt_beat_this_live_process(nullptr, 0.0, audio.data(), 10, &keep, nullptr), 0);
}

// The whole path through the header alone. The network is an oracle that
// knows a beat falls every 25 frames (120 BPM, from time zero); logit p is
// about frame p + 1, the checkpoint's shift. If the clock or the shift were
// wrong anywhere between capture and tracker, the beats would come out off
// the half-second grid.
static int oracleStep(void*, const float*, size_t frames, size_t, int64_t position, float* beat_logits,
                      float* downbeat_logits) {
    for (size_t f = 0; f < frames; ++f) {
        const int64_t frame = position + static_cast<int64_t>(f) + 1;
        beat_logits[f] = frame % 25 == 0 ? 4.0f : -4.0f;
        downbeat_logits[f] = frame % 100 == 0 ? 4.0f : -4.0f;
    }
    return 1;
}

TEST(BeatThisLiveApi, FollowsTheBeatOnTheCaptureClockEndToEnd) {
    constexpr double kRate = 48000.0;
    constexpr size_t kBlock = 512;
    const std::vector<float> audio(static_cast<size_t>(20.0 * kRate), 0.0f);

    tt_beat_this_live_config front_cfg;
    tt_beat_this_live_config_defaults(&front_cfg, kRate);
    FrontHandle front;
    front.ptr = tt_beat_this_live_create(&front_cfg, &oracleStep, nullptr, nullptr);
    tt_live_config cfg;
    tt_live_config_defaults(&cfg, kRate);
    LiveHandle live;
    live.ptr = tt_live_create_for_beat_this_live(&cfg, nullptr);
    ASSERT_NE(front.ptr, nullptr);
    ASSERT_NE(live.ptr, nullptr);

    // The shell's queue, played here by a vector the audio side drains.
    std::vector<Observed> queue;
    size_t delivered = 0;
    std::vector<double> beats;
    double now = 0.0;
    for (size_t i = 0; i + kBlock <= audio.size(); i += kBlock) {
        ASSERT_EQ(tt_beat_this_live_process(front.ptr, now, audio.data() + i, kBlock, &keep,
                                            &queue),
                  1);
        now += static_cast<double>(kBlock) / kRate;
        for (; delivered < queue.size(); ++delivered) {
            tt_live_observe(live.ptr, queue[delivered].time, queue[delivered].beat,
                            queue[delivered].downbeat);
        }
        double beat = 0.0;
        while (tt_live_take_beat(live.ptr, now, 0.05, &beat)) beats.push_back(beat);
    }

    ASSERT_GT(beats.size(), 20u);
    for (size_t i = beats.size() / 2; i < beats.size(); ++i) {
        EXPECT_NEAR(beats[i] - beats[i - 1], 0.5, 0.01) << "beat " << i;
        EXPECT_NEAR(beats[i], std::round(beats[i] / 0.5) * 0.5, 0.02) << "beat " << i;
    }
}
