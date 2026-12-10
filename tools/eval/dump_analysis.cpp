// Dumps one file's offline analysis as JSON, for research/eval to score.
//
// Why a tool and not a Python port: the thing being measured has to be the
// thing that ships. A reimplementation of the downbeat scorer in Python would
// produce numbers about the reimplementation, and the first time the two drifted
// the evaluation would be measuring the wrong program without saying so. This
// runs the same core the app runs and prints what it concluded.
//
//   dump_analysis <song.mp3>                 decode WAV, FLAC or MP3
//   dump_analysis <clip.f32> <sample_rate>   raw 32-bit float mono, native order
//   dump_analysis <audio> [rate] --salience <file> [calibration]
//                                            replace the built-in cues with a
//                                            per-beat salience read from a file
//
// The second form exists so the synthetic clips in research/tiktak/synth.py can
// be scored without inventing a file format between here and there — they are
// already float arrays in memory.
//
// --salience is the seam in analysis/downbeat.hpp made reachable from outside:
// one finite number per beat, whitespace-separated, `#` starts a comment. The
// values keep their original scale: the resolver will not turn an almost-flat
// model output into unit-variance evidence. The beat grid still comes from the
// core's own tracker, and the bar length and phase still come from the core's
// own resolver — only the per-beat scorer is swapped. That is exactly the
// substitution an ONNX model will make, which is what lets a model be *scored*
// through the shipping resolver before a line of it is ported: run once to get
// the beats, sample the model's activation at those beat times, run again with
// the file. The count must match the beat count exactly; a mismatch is an
// error, not an alignment guess.
//
// A backend's calibration is three numbers — --salience-min-range,
// --salience-min-phase-margin, --salience-min-meter-margin — and they are
// passed together or not at all. Since the resolver no longer rescales
// arbitrary backend output, all three live in that backend's own units and
// none of them has a universal model-independent value. Supplying a range gate
// while inheriting the cue backend's margins would report `downbeat_confident`
// judged by numbers belonging to a different scorer, so it is refused.
//
// Output is one JSON object on stdout. Times are printed at full double
// precision because this is a machine format: a diff between two runs should
// show a change in behaviour, never a change in rounding.
//
// The grid cache is deliberately not consulted or written. An evaluation that
// silently scored a blob analysed under an older configuration would be the
// worst possible failure here, and the run is cheap enough not to need it.
#include "tiktak/tiktak.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <iterator>
#include <string>
#include <deque>
#include <vector>

// Internal, on purpose: resolveMeter is the seam itself, and going through the
// public C API instead would mean growing that API for a research need. The
// parity tools set the precedent.
#include "analysis/downbeat.hpp"
#include "dsp/resample.hpp"
#include "ml/beatnet.hpp"
#if TIKTAK_HAVE_ML
#include "ml/beat_this.hpp"
#include "ml/beat_this_session.hpp"
#include "ml/beat_this_live.hpp"
#include "ml/beat_this_live_session.hpp"
#endif
#include "analysis/offline.hpp"
#include "render/click.hpp"
#include "tracking/bar.hpp"
#include "tracking/live.hpp"
#include "tracking/particle.hpp"

#if defined(TIKTAK_HAVE_DECODE)
#include "decode/decoder.hpp"
#endif

namespace {

std::vector<float> readRaw(const char* path) {
    std::FILE* file = std::fopen(path, "rb");
    if (!file) return {};
    std::fseek(file, 0, SEEK_END);
    const long bytes = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    if (bytes <= 0) {
        std::fclose(file);
        return {};
    }
    std::vector<float> samples(static_cast<std::size_t>(bytes) / sizeof(float));
    if (std::fread(samples.data(), sizeof(float), samples.size(), file) != samples.size()) {
        std::fclose(file);
        return {};
    }
    std::fclose(file);
    return samples;
}

// One value per beat, whitespace-separated, `#` to end of line. Text rather
// than binary because the writer is a numpy one-liner and the file is worth
// being able to look at when a result surprises.
// The model's weights, as bytes. The core does no I/O and takes the blob.
bool readBytes(const char* path, std::vector<unsigned char>& out) {
    std::FILE* file = std::fopen(path, "rb");
    if (!file) return false;
    std::fseek(file, 0, SEEK_END);
    const long bytes = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    out.resize(static_cast<std::size_t>(bytes));
    const bool ok = std::fread(out.data(), 1, out.size(), file) == out.size();
    std::fclose(file);
    return ok;
}

bool readSalience(const char* path, std::vector<double>& out,
                  std::string& error) {
    std::FILE* file = std::fopen(path, "rb");
    if (!file) {
        error = "cannot open salience file";
        return false;
    }

    std::string text;
    char block[4096];
    std::size_t got;
    while ((got = std::fread(block, 1, sizeof(block), file)) > 0) {
        text.append(block, got);
    }
    std::fclose(file);

    std::size_t i = 0;
    while (i < text.size()) {
        const char c = text[i];
        if (c == '#') {
            while (i < text.size() && text[i] != '\n') ++i;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
        } else {
            char* end = nullptr;
            const double value = std::strtod(text.c_str() + i, &end);
            const std::size_t consumed = static_cast<std::size_t>(end - (text.c_str() + i));
            if (consumed == 0) {
                error = "invalid salience token at byte " + std::to_string(i);
                return false;
            }
            if (!std::isfinite(value)) {
                error = "non-finite salience value " +
                        std::to_string(out.size() + 1) + " at byte " +
                        std::to_string(i);
                return false;
            }
            out.push_back(value);
            i += consumed;
        }
    }
    return true;
}

struct VetoInterval {
    double onset_sec = 0.0;
    double close_sec = 0.0;
    double committed_bpm = 0.0;
};

// A fixed schedule is the smallest seam that lets the Python experiment replay
// a stateful policy through the real particle filter. The schedule is rebuilt
// from each replay until it reaches a fixed point; this class only applies it.
// It deliberately knows nothing about the decoder or annotations.
struct AnchorVetoSchedule {
    std::vector<VetoInterval> intervals;
    std::size_t next = 0;
    std::size_t applied_frames = 0;
    // Proposal onsets are observed on the audio-callback clock. Model frames
    // carry the start of their 64 ms feature window, so comparing a schedule
    // with that timestamp would apply every decision roughly one window late.
    // dump_analysis sets this to the current callback time before observations;
    // the fallback keeps the seam usable outside cached-model replay.
    double decision_time_sec = -1.0;

    double resolve(double time_sec, double measured_bpm) {
        if (decision_time_sec >= 0.0) time_sec = decision_time_sec;
        while (next < intervals.size() &&
               time_sec >= intervals[next].close_sec) {
            ++next;
        }
        if (next >= intervals.size()) return measured_bpm;
        const VetoInterval& interval = intervals[next];
        if (time_sec < interval.onset_sec) return measured_bpm;
        ++applied_frames;
        return tiktak::tracking::octaveNearest(measured_bpm,
                                               interval.committed_bpm);
    }

    static double callback(void* context, double time_sec, double measured_bpm) {
        return static_cast<AnchorVetoSchedule*>(context)->resolve(time_sec,
                                                                  measured_bpm);
    }
};

// The registered matched-cost comparison policies, decided **online**.
//
// They were first built as fixed schedules, like the decoder, and that does not
// work: a schedule has to name every proposal in advance, but delaying an
// octave change shifts the whole trajectory and creates proposals the baseline
// never had, so the schedule must grow and each growth creates more. Measured
// on RWC_C003, `debounce_1.5` never reached a fixed point in forty passes, and
// not for want of precision — its *decisions* kept changing, while every one of
// the 21 decoder arms settled. The decoder is threshold-gated and contracts;
// debounce is not and need not.
//
// Here they see their own consequences, which is what they would do in the
// product, and no iteration is involved at all.
// The listener of eval/PREREGISTERED_octave_press.md, sections 1 to 3.
//
// Driven from the poll loop and not from the anchor resolver, for a reason that
// is not stylistic: a press re-seeds the cloud and moves the anchor, and doing
// that from inside `submit` would re-enter the filter while it is mid-frame. It
// is also where a shell would do it — a person presses a button between
// callbacks, not inside one.
//
// Two shapes. `Press` is online, and has to be: its own presses change which
// stretches are at the wrong level afterwards, so the set of press times cannot
// be computed in advance. That is the same fixed-point problem the veto's
// comparison policies had, and it was expensive to learn once. `Scheduled`
// replays a list of (time, k) taken from a `Press` run, which is exactly what
// the registered `press_random` and `press_delayed` controls are.
struct SimulatedListener {
    enum class Kind { None, Press, Scheduled };

    Kind kind = Kind::None;
    double notice_sec = 2.0;
    int max_presses = 3;
    // Everything else here warms up for five seconds; before that there is
    // nothing on screen to be wrong about.
    double warmup_sec = 5.0;

    // Annotated beat times. The listener knows the metrical level and nothing
    // else, and this is how it knows it.
    std::vector<double> reference;

    // For the controls: when to press and which way, decided elsewhere.
    std::vector<double> scheduled_time;
    std::vector<double> scheduled_k;
    std::size_t next_scheduled = 0;

    double wrong_since_sec = -1.0;
    double last_press_sec = -1.0;
    int presses = 0;
    int refusals = 0;
    std::vector<double> press_time;
    std::vector<double> press_k;
    std::vector<double> press_accepted;

    // The annotated local tempo: 60 over the median inter-beat interval within
    // four beats either side. Local rather than whole-recording because a
    // listener hears the tempo now, and a song that changes tempo has not made
    // its opening wrong.
    double referenceBpm(double t) const {
        if (reference.size() < 2) return 0.0;
        const auto it = std::lower_bound(reference.begin(), reference.end(), t);
        const auto index = static_cast<std::ptrdiff_t>(it - reference.begin());
        const auto count = static_cast<std::ptrdiff_t>(reference.size());
        const std::ptrdiff_t low = std::max<std::ptrdiff_t>(0, index - 4);
        const std::ptrdiff_t high = std::min<std::ptrdiff_t>(count - 1, index + 4);
        if (high - low < 1) return 0.0;
        std::vector<double> gaps;
        gaps.reserve(static_cast<std::size_t>(high - low));
        for (std::ptrdiff_t i = low + 1; i <= high; ++i) {
            const double gap = reference[static_cast<std::size_t>(i)] -
                               reference[static_cast<std::size_t>(i - 1)];
            if (gap > 0.0) gaps.push_back(gap);
        }
        if (gaps.empty()) return 0.0;
        std::sort(gaps.begin(), gaps.end());
        const double median = gaps[gaps.size() / 2];
        return median > 0.0 ? 60.0 / median : 0.0;
    }

    // How many whole octaves the published tempo is from the annotated level,
    // and 0 when it is either right or wrong in a way no octave button fixes.
    // The second clause is what keeps a 3:2 error from being credited to a
    // control that cannot address it.
    int wrongLevel(double t, double published_bpm) const {
        const double ref = referenceBpm(t);
        if (!(ref > 0.0) || !(published_bpm > 0.0)) return 0;
        const double r = std::log2(published_bpm / ref);
        const int k = -static_cast<int>(std::lround(r));
        if (k == 0) return 0;
        return std::fabs(r + k) > std::log2(1.08) ? 0 : k;
    }

    void record(double now, int k, bool accepted) {
        press_time.push_back(now);
        press_k.push_back(static_cast<double>(k));
        press_accepted.push_back(accepted ? 1.0 : 0.0);
        // A refusal still costs the listener its notice period. Somebody whose
        // button does nothing does not press it fifty times a second.
        last_press_sec = now;
        if (accepted) {
            ++presses;
        } else {
            ++refusals;
        }
    }

    void tick(double now, tiktak::tracking::LiveTracker& tracker) {
        if (kind == Kind::None) return;

        if (kind == Kind::Scheduled) {
            while (next_scheduled < scheduled_time.size() &&
                   now >= scheduled_time[next_scheduled]) {
                const int k = static_cast<int>(scheduled_k[next_scheduled]);
                ++next_scheduled;
                if (k == 0) continue;
                const bool ok =
                    tracker.setOctaveOffset(tracker.octaveOffset() + k);
                record(now, k, ok);
            }
            return;
        }

        if (now < warmup_sec) return;
        const int k = wrongLevel(now, tracker.estimate(now).bpm);
        if (k == 0) {
            wrong_since_sec = -1.0;
            return;
        }
        if (wrong_since_sec < 0.0) wrong_since_sec = now;
        if (now - wrong_since_sec < notice_sec) return;
        if (presses >= max_presses) return;
        if (last_press_sec >= 0.0 && now - last_press_sec < notice_sec) return;

        record(now, k, tracker.setOctaveOffset(tracker.octaveOffset() + k));
    }
};

struct OnlineOctavePolicy {
    enum class Kind { None, Debounce, RateLimit, TotalBan };

    Kind kind = Kind::None;
    double seconds = 0.0;  // D for debounce, N for the rate limit

    // The held level, and the same rule the decoder's event extraction uses:
    // it follows the estimator while that stays inside the octave and freezes
    // the moment an octave away is proposed. Following `measured` rather than
    // the published BPM matches what `held_octave_bpm_` already does in the
    // core's freeze arm; the tracker's own published tempo is not reachable
    // from here without re-entering `estimate()` on the audio thread.
    double committed_bpm = 0.0;
    double disagreement_since_sec = -1.0;
    double last_change_sec = -1.0;

    // Set from the poll loop, like `decision_time_sec`. Only the total ban
    // reads it: §7 words that policy as "no octave change after first lock",
    // and without this it would start banning during acquisition, which is a
    // different and already-measured problem.
    bool locked = false;
    double decision_time_sec = -1.0;
    std::size_t applied_frames = 0;

    // Near a power of two, at the 8% the labels and the live benchmark use.
    // Plain rounding in log space would call every ratio in (1.41, 2.83) a
    // doubling, and a 3:2 tempo relation sits inside it.
    static int octaveIndex(double measured_bpm, double committed_bpm) {
        if (!(measured_bpm > 0.0) || !(committed_bpm > 0.0)) return 0;
        const double exponent = std::log2(measured_bpm / committed_bpm);
        const int k = static_cast<int>(std::lround(exponent));
        if (k == 0) return 0;
        return std::fabs(exponent - k) > std::log2(1.08) ? 0 : k;
    }

    double resolve(double time_sec, double measured_bpm) {
        const double now = decision_time_sec >= 0.0 ? decision_time_sec : time_sec;
        if (kind == Kind::None || !(measured_bpm > 0.0)) return measured_bpm;
        if (!(committed_bpm > 0.0)) {
            committed_bpm = measured_bpm;
            return measured_bpm;
        }
        if (octaveIndex(measured_bpm, committed_bpm) == 0) {
            // Inside the octave the level simply follows, so a band drifting
            // 128 to 132 is never a proposal and never debounced.
            committed_bpm = measured_bpm;
            disagreement_since_sec = -1.0;
            return measured_bpm;
        }
        if (disagreement_since_sec < 0.0) disagreement_since_sec = now;

        bool block = false;
        switch (kind) {
            case Kind::Debounce:
                block = (now - disagreement_since_sec) < seconds;
                break;
            case Kind::RateLimit:
                block = last_change_sec >= 0.0 &&
                        (now - last_change_sec) < seconds;
                break;
            case Kind::TotalBan:
                block = locked;
                break;
            case Kind::None:
                break;
        }
        if (block) {
            ++applied_frames;
            return tiktak::tracking::octaveNearest(measured_bpm, committed_bpm);
        }
        committed_bpm = measured_bpm;
        last_change_sec = now;
        disagreement_since_sec = -1.0;
        return measured_bpm;
    }

    static double callback(void* context, double time_sec, double measured_bpm) {
        return static_cast<OnlineOctavePolicy*>(context)->resolve(time_sec,
                                                                  measured_bpm);
    }
};

struct BeatAudit {
    std::size_t block_index = 0;
    std::vector<double> beats;
    std::vector<double> emit;
    std::vector<double> positions;
    std::vector<double> meters;
    std::vector<double> confident;

    static void observe(void* opaque, double beat_sec, long long,
                        double, int meter, int position, bool is_confident) {
        auto& self = *static_cast<BeatAudit*>(opaque);
        self.beats.push_back(beat_sec);
        self.emit.push_back(static_cast<double>(self.block_index));
        self.positions.push_back(static_cast<double>(position));
        self.meters.push_back(static_cast<double>(meter));
        self.confident.push_back(is_confident ? 1.0 : 0.0);
    }
};

bool readVetoSchedule(const char* path, AnchorVetoSchedule& schedule,
                      std::string& error) {
    std::vector<double> values;
    if (!readSalience(path, values, error)) return false;
    if (values.size() % 3 != 0) {
        error = "anchor veto schedule needs onset, close and committed BPM per row";
        return false;
    }
    schedule.intervals.reserve(values.size() / 3);
    for (std::size_t i = 0; i < values.size(); i += 3) {
        const VetoInterval interval{values[i], values[i + 1], values[i + 2]};
        if (!(interval.onset_sec >= 0.0) ||
            !(interval.close_sec > interval.onset_sec) ||
            !(interval.committed_bpm > 0.0)) {
            error = "invalid anchor veto interval " + std::to_string(i / 3 + 1);
            return false;
        }
        if (!schedule.intervals.empty() &&
            interval.onset_sec < schedule.intervals.back().close_sec) {
            error = "anchor veto intervals must be sorted and non-overlapping";
            return false;
        }
        schedule.intervals.push_back(interval);
    }
    return true;
}

// The network's own input, frame by frame, as a binary file.
//
// Written here rather than in tools/parity/dump_beatnet.cpp, which already
// dumps the same vector, for one reason: that tool reads raw f32, and every
// room number this dump will be compared against came through the decoder in
// *this* tool. Decoding the captures a second way would put the experiment on
// a different signal from the results it is measured against.
//
// Binary and not CSV because 272 values at 50 frames a second is about 7 MB a
// track as float32 and roughly five times that as text, and nothing reads it
// by eye.
//
// The header is self-describing on purpose. The two halves are **two channels,
// not one frequency axis** — `filterbank` is log10(1 + magnitude) over 136
// log-spaced bands, `difference` is its positive frame-to-frame rise — and a
// reader that treated the 272 as contiguous frequencies would find peaks that
// straddle the seam and mean nothing. The counts are written separately so
// that mistake is impossible rather than merely discouraged.
bool writeFeatures(const char* path, const std::vector<float>& samples,
                   double rate, std::string& error) {
    using Features = tiktak::ml::BeatNetFeatures;
    Features features(rate);

    std::vector<double> times;
    std::vector<float> rows;
    // The same odd-sized blocks the analysers are fed, so framing invariance is
    // exercised by the dump rather than assumed by it.
    constexpr std::size_t kBlock = 4099;
    for (std::size_t pos = 0; pos < samples.size(); pos += kBlock) {
        const std::size_t take = std::min(kBlock, samples.size() - pos);
        features.process(samples.data() + pos, take,
                         [&](const float* row, std::size_t count, double time_sec) {
                             times.push_back(time_sec);
                             rows.insert(rows.end(), row, row + count);
                         });
    }
    if (times.empty()) {
        error = "no frames produced";
        return false;
    }

    std::FILE* file = std::fopen(path, "wb");
    if (!file) {
        error = "cannot open feature file for writing";
        return false;
    }

    const std::uint32_t header[] = {
        0x44465454u,                                   // "TTFD", little-endian
        1u,                                            // version
        0x01020304u,                                   // byte order check
        static_cast<std::uint32_t>(sizeof(float)),     // value size
        static_cast<std::uint32_t>(times.size()),      // frames
        static_cast<std::uint32_t>(Features::kFilters),          // filterbank
        static_cast<std::uint32_t>(Features::kFeatures -
                                   Features::kFilters),          // difference
    };
    const double scalars[] = {Features::kFrameRate, rate};

    bool ok = std::fwrite(header, sizeof(std::uint32_t),
                          std::size(header), file) == std::size(header);
    ok = ok && std::fwrite(scalars, sizeof(double), std::size(scalars), file) ==
                   std::size(scalars);
    // Times and values in separate blocks rather than interleaved: a reader
    // wanting only the timeline should not have to stride over 272 floats.
    ok = ok && std::fwrite(times.data(), sizeof(double), times.size(), file) ==
                   times.size();
    ok = ok && std::fwrite(rows.data(), sizeof(float), rows.size(), file) ==
                   rows.size();
    ok = std::fclose(file) == 0 && ok;
    if (!ok) error = "short write to feature file";
    return ok;
}

// JSON has no way to say "not a number", and a reader that meets NaN either
// throws or silently invents null. Analysis of silence legitimately produces
// none of these values, so they are reported as 0 with the empty beat list
// alongside saying why.
double finiteOrZero(double value) {
    return std::isfinite(value) ? value : 0.0;
}

void printTimes(const char* name, const std::vector<double>& times, bool last) {
    std::printf("  \"%s\": [", name);
    for (std::size_t i = 0; i < times.size(); ++i) {
        std::printf("%s%.17g", i ? ", " : "", times[i]);
    }
    std::printf("]%s\n", last ? "" : ",");
}

// The bare minimum of JSON string escaping — enough for a file path, which is
// the only string this prints. A path with a quote or a backslash in it is
// ordinary on Windows and must not produce a broken document.
std::string escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

using tiktak::analysis::BeatFeature;

std::vector<double> cueColumn(const std::vector<BeatFeature>& features,
                              double BeatFeature::*member) {
    std::vector<double> out;
    out.reserve(features.size());
    for (const BeatFeature& f : features) out.push_back(f.*member);
    return out;
}

bool nonnegativeFinite(const char* text, double& value) {
    char* end = nullptr;
    value = std::strtod(text, &end);
    return end != text && *end == '\0' && value >= 0.0 && std::isfinite(value);
}

// The device-sized buffer the live path is driven in. At namespace scope
// because the activation dump has to feed the model in exactly these blocks:
// its emission schedule is what the replay reproduces, and a schedule recorded
// under a different block size is a schedule for a different run.
constexpr std::size_t kLiveBlock = 512;

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> positional;
    std::string salience_path;
    std::string features_path;
    // A beat grid supplied from outside, so that a bad grid and a bad scorer
    // can be told apart. The bar-line stage takes the beats as given, and when
    // the tracker is an octave out every bar line is wrong for a reason that
    // has nothing to do with the downbeat cues. Replacing the grid isolates
    // the resolver; it is a research seam and never a product path.
    std::string beats_path;
    // The three numbers a backend calibrates as one set. Defaulted from the
    // built-in cue backend and overridden together — see the loop below for
    // why passing only some of them is refused.
    const tiktak::analysis::DownbeatConfig cue_defaults;
    double salience_min_range = cue_defaults.min_salience_range;
    double salience_min_phase = cue_defaults.min_phase_margin;
    double salience_min_meter = cue_defaults.min_meter_margin;
    int calibration_given = 0;
    // Fixes the tempo instead of estimating it, so an evaluation can separate
    // "the tempo hypothesis was wrong" from "the phase drifted at the right
    // tempo" — two failures that look identical in a beat grid and need
    // opposite fixes.
    double bpm_hint = 0.0;
    // Runs the causal microphone tracker over the file instead of the offline
    // analyser. Everything measured so far has been the offline path; the live
    // one ships in the microphone mode and had never been scored on real music
    // at all, which this exists to fix.
    bool live = false;
    // Seeds the causal tracker with the tempo the offline analyser found, which
    // is what the backing-track case can actually do: the app is playing the
    // file, so it has already analysed it and the microphone does not have to
    // rediscover the tempo from a dense mix.
    bool live_seed = false;
    // Prints the onset function itself, for experiments on the statistics the
    // live tracker derives from it — measuring a proposed confidence change in
    // Python first is a rebuild per idea cheaper.
    bool dump_odf = false;
    // Prints the learned activation the causal path runs on, before any decoder
    // has touched it.
    //
    // This is the measurement the live work has been missing. The benchmark's
    // largest single failure is recall — beats that were there and were not
    // found — and every experiment so far has asked which *decoder* loses them,
    // which cannot be answered while nobody has checked whether the activation
    // has a peak at those beats at all. With this dumped the question becomes
    // arithmetic: the maximum activation inside the same 70 ms window the score
    // uses, around each annotated beat, with no decoder involved in the answer.
    //
    // Computed by a second pass over the same samples through
    // ml::BeatNetActivation — the class LiveTracker itself holds — rather than
    // by a hook inside the tracker. A hook would put a research need inside a
    // real-time class that ships; a second pass through the same class cannot
    // disagree with the tracker about what the activation is.
    bool dump_activation = false;
    // S0: reset only BeatNetModel's recurrent state immediately before the
    // first feature frame at k * horizon. Zero keeps the ordinary uninterrupted
    // model. This applies to the dumped activation pass, which is then replayed
    // through the unchanged LiveTracker and BarTracker.
    double activation_reset_horizon = 0.0;
    // Overrides for the live tracker's lock/release hysteresis, so a threshold
    // can be chosen on one batch and validated on another without a rebuild.
    double live_lock = 0.0;
    double live_release = 0.0;
    // Drives the particle filter from an activation computed elsewhere instead
    // of from the built-in onset function. The same seam as --salience on the
    // offline resolver, and for the same reason: the observation model is what
    // the live path's confidence was measured down to, and swapping it is the
    // only way to find out whether that diagnosis was right.
    std::string activation_path;
    // The model's second channel, cached beside the first. Supplying it as a
    // separate file is what makes the controls possible: a shuffled or
    // substituted downbeat channel is a different file through the same
    // binary, so the arms differ in the evidence and in nothing else.
    std::string downbeat_path;
    bool live_bars = false;
    SimulatedListener listener;
    std::string press_reference_path;
    std::string press_schedule_path;
    double activation_fps = 50.0;
    // Reproduce when a BeatNet frame becomes available, not only the timestamp
    // written on it. Off by default so earlier external-activation experiments
    // retain their callback cadence; octave-veto cached replay turns it on.
    bool activation_model_timing = false;

    // Recorded frame-release times, one per activation frame, from a
    // --dump-activation run on the same audio. Supersedes the analytic delay
    // in `activation_model_timing`: that modelled only the feature window and
    // ignored the resampler's filter delay and the stream's own buffering, and
    // twenty of twenty RWC recordings failed parity under it.
    std::string activation_emit_path;

    // The model's own frame timestamps, one per activation frame. Supplied
    // rather than reconstructed because the reconstruction is a different
    // double: see the note on `activation_times` where it is printed.
    std::string activation_time_path;

    // M0a: replay the shipped BarTracker on an explicitly supplied tactus
    // grid. Beat values are timestamps; emit values are one-based 512-sample
    // block indices. Keeping this beside activation replay preserves the exact
    // frame and publication clocks without adding an experimental hook to the
    // product class.
    std::string bar_replay_beats_path;
    std::string bar_replay_emit_path;
    bool bar_latest_path_phase = false;
    double bar_phase_switch_cost = std::numeric_limits<double>::quiet_NaN();

    // The matched-cost comparison policies, one at a time.
    OnlineOctavePolicy online_policy;
    // The same swap, but made by the core itself rather than handed to it: the
    // tracker computes the activation from the audio through its own front end.
    // --live-activation answers "would a better observation help"; this answers
    // "does the thing we would ship actually do it", which is a different
    // question and the one that matters now.
    //
    // Repeatable. Given more than once the core averages the checkpoints over a
    // single front end, which is the arm eval/PREREGISTERED_ensemble_in_core.md
    // is about; the order does not matter to a mean, and it is not recorded.
    std::vector<std::string> model_paths;
    // The offline path's replacement for a beat tracker from 2007. Decodes,
    // resamples to the model's rate, runs the network and picks the peaks —
    // the same code an app would run, not a research approximation of it.
    std::string beat_this_path;
    // Beat This! Live as the tracker's front end, end to end through the core:
    // streaming resampler and log-mel, the ONNX step, the tracker. A chunk's
    // frames are released together, `beat_this_live_delay` after the time of
    // its last frame (default: half the mel window, plus the registered p95
    // cost of one call — 9.6 ms at one or two frames, 8.1 ms at four — plus
    // 20 ms when the audio has to be resampled). That is the schedule
    // research/eval/live_vs_zero.py registered, so the two run on the same
    // blocks. Four frames a call is the default, as in the core.
    std::string beat_this_live_path;
    double beat_this_live_chunk = 4.0;
    double beat_this_live_delay = -1.0;
    double beat_this_live_shift = 1.0;
    bool beat_this_live_untuned = false;
#if TIKTAK_HAVE_ML
    std::size_t live_network_frames = 0;
    bool live_network_failed = false;
    // With --dump-activation: every observation the front end produced, its
    // time, both probabilities and the block that released it, so the run can
    // be checked against a replay of the same evidence.
    std::vector<double> live_dump_times, live_dump_beat, live_dump_downbeat, live_dump_emit;
#endif
    // The product's learned file path: the analyser itself runs Beat This!
    // through the seam a phone would use, so bpm, metre, bar lines and margins
    // all come from one decision. --beat-this, the research seam, only swaps
    // the beats and the bar lines in after the onset analysis has run.
    std::string learned_path;
    // The tempo posterior's shape, so the octave choice can be swept over a real
    // annotated corpus without a rebuild per point. Zero means "leave the
    // shipped default alone", the same convention --live-lock already uses.
    // Deliberately not part of the calibration table below: those three are one
    // indivisible backend calibration, and these are independent knobs.
    // What it costs the bar line to move. NaN means "leave the shipped default
    // alone", which is infinity; anything finite turns the decoder on, so the
    // sweep that chose the costs can be repeated against the real resolver
    // rather than against the Python prototype.
    double phase_switch_cost = std::numeric_limits<double>::quiet_NaN();
    double tempo_prior_centre = 0.0;
    double tempo_prior_width = 0.0;
    double tempo_comb_harmonics = 0.0;
    double tempo_comb_decay = 0.0;
    // The same two numbers for the causal path, which carries its own copy of
    // the belief in ParticleFilterConfig. They are separate flags rather than
    // one, because the two paths were calibrated apart and a sweep that moved
    // both at once could not say which one paid.
    double live_prior_centre = 0.0;
    double live_prior_width = 0.0;
    // The filter's observation constants. They were calibrated against spectral
    // flux, in units where "a beat is worth about one"; BeatNet hands it a
    // probability instead, which is a different distribution with the same
    // nominal scale, and nothing re-derived these when the model arrived.
    // Manual mode: the period is pinned and the room is asked only where the
    // beat falls. Not a shippable path on its own — the tempo has to come from
    // somewhere — but it is the only way to measure the ceiling of "the period
    // is supplied by something else", which is a different question from
    // --live-seeded's "the period starts out right and may drift".
    double live_manual_bpm = 0.0;
    double live_prior_rate = 0.0;
    double live_observation_gain = 0.0;
    double live_onset_exponent = 0.0;
    double live_beat_gain = 0.0;
    // How far the cloud is allowed to move and to jump between resamples. These
    // are the filter's tempo agility, and they are exposed because the oracle
    // experiment made agility the question: fed a pulse at every annotated beat,
    // the filter still recalls 92% of GTZAN and 52% of SMC, and the shortfall
    // correlates with how much the recording's tempo moves. Before reaching for
    // somebody else's decoder it is worth knowing whether ours has a setting.
    double live_roughening = 0.0;
    double live_regeneration = -1.0;  // 0 is a meaningful value here
    // The filter's beat window. resolveFilter still floors it at a frame and a
    // half of the live ODF's hop, so it is only exact where it clears that.
    double live_beat_window = 0.0;
    // Non-zero: give the live tracker the configuration the C API gives it for
    // this rate (liveConfigFor) instead of the analysis ODF's. A tracker fed
    // through observe() never runs that ODF, but its hop still sets the beat
    // window's floor: 0.087 for a 22,050 Hz file against the phone's 0.05.
    double live_capture_config = 0.0;

    // The filter's own sampling, which no run had varied: one fixed seed and a
    // cloud of 512. The tracker turns differences far below audibility into
    // different verdicts on some recordings, so how much of a per-recording
    // result is the draw, rather than the music, is a number every paired
    // comparison needs and nobody had measured. 0 leaves the core's values.
    double live_rng_seed = 0.0;
    double live_particles = 0.0;

    // A digital gain, in dB, on what the live tracker hears and on nothing
    // else. BeatNet's features are log10(1 + |X|) with no scale in front, so
    // what it sees depends on the level: 12 dB down alone changed 17 of 20
    // excerpts. This is the dose-response arm for that — the look, with no core
    // change, at whether normalising the level is worth building. 0 is the
    // ungained path exactly.
    double live_input_gain_db = 0.0;

    // A listening metronome on a loudspeaker, closed around the tracker: our own
    // click mixed into what it hears at every beat it hands out, and each of
    // those beats gated out of its input as LiveMetronome gates them. No
    // published live number had either — the tracker was always scored deaf to
    // its own output — so these are the arms that price speaker mode. The gain
    // is on the click's nominal sound; NaN mixes nothing.
    bool live_click_gate = false;
    double live_click_db = std::numeric_limits<double>::quiet_NaN();
    // ActivationTempoConfig::mask_gaps off: gaps heard as silence, the old
    // behaviour, for the arm that compares it with the mask under gating.
    bool live_anchor_gap_zeros = false;
    // BeatNetInput::antialias: low-pass the capture before BeatNet's
    // resampler decimates it. Inert on 22.05 kHz audio, where it never does.
    bool live_antialias = false;
    // BeatNetInput::level_floor_dbfs: lift quieter captures to this; 0 is off.
    double live_level_floor = 0.0;

    // Soft octave holding: the filter's tempo prior is re-centred on what an
    // autocorrelation over the activation history makes of the tempo, instead
    // of on a fixed belief about musical tempo. Off in the core by default,
    // so these are how the corpus gets to answer whether it should be.
    // Follows the core rather than overriding it. Initialising this to false
    // silently forced the anchor off on every run that did not pass
    // --live-anchor, so a sweep of "the shipped defaults" reproduced free
    // running exactly and looked like the feature doing nothing.
    bool live_anchor = tiktak::tracking::LiveConfig{}.anchor_tempo;
    double live_anchor_width = 0.0;
    double live_anchor_margin = -1.0;
    double live_anchor_window = 0.0;
    double live_anchor_min_window = 0.0;
    // LiveConfig::anchor_octave_hold_sec: the core's own octave hold, as
    // against --live-octave-debounce, the research seam it was measured on.
    double live_anchor_hold = 0.0;

    // How often the per-second series below are sampled. One a second is what
    // every experiment before this one was measured at and stays the default,
    // so nothing already published moves.
    //
    // The octave-veto pre-registration needs much finer: it defines a proposal
    // as a run of frames of one sign of `k`, closing after a second at `k = 0`,
    // and a series sampled at exactly that period cannot resolve the thing it
    // is defined by. Fifty is the activation frame rate, which is as fine as
    // this can usefully go — `estimate()` and `tempoFromActivation()` are both
    // const and both read state that only moves once a frame, so asking more
    // often returns the same answer and, crucially, cannot change the run.
    double live_sample_hz = 1.0;
    // A research replay schedule: onset, close, committed BPM. The decoder
    // remains in Python as the single implementation of the registered formula;
    // this file only gives its decisions the real live-core consequences.
    std::string live_anchor_veto_path;
    // The arms of eval/PREREGISTERED_octave_freeze.md that need code. The
    // third, clearing the anchor at a raised threshold, is already reachable
    // through --live-anchor-margin on its own.
    bool live_octave_freeze = false;
    bool live_margin_abstain = false;
    double live_freeze_timeout = 0.0;

    // The whitening exponent, reachable so a room recording can be measured
    // with and without it. 0 divides every band by peak^0, which is the same
    // arithmetic with whitening off, so one knob covers both arms. Negative
    // means "not given" and cannot be typed — the parser refuses it.
    double odf_whitening_strength = -1.0;

    struct Threshold {
        const char* flag;
        double* target;
    };
    const Threshold thresholds[] = {
        {"--salience-min-range", &salience_min_range},
        {"--salience-min-phase-margin", &salience_min_phase},
        {"--salience-min-meter-margin", &salience_min_meter},
    };
    const Threshold tempo_knobs[] = {
        {"--tempo-prior-centre", &tempo_prior_centre},
        {"--tempo-prior-width", &tempo_prior_width},
        {"--tempo-comb-harmonics", &tempo_comb_harmonics},
        {"--tempo-comb-decay", &tempo_comb_decay},
        {"--live-prior-centre", &live_prior_centre},
        {"--live-prior-width", &live_prior_width},
        {"--live-manual-bpm", &live_manual_bpm},
        {"--live-prior-rate", &live_prior_rate},
        {"--live-observation-gain", &live_observation_gain},
        {"--live-onset-exponent", &live_onset_exponent},
        {"--live-beat-gain", &live_beat_gain},
        {"--live-roughening", &live_roughening},
        {"--live-regeneration", &live_regeneration},
        {"--live-beat-window", &live_beat_window},
        {"--live-capture-config", &live_capture_config},
        {"--live-rng-seed", &live_rng_seed},
        {"--live-particles", &live_particles},
        {"--live-anchor-width", &live_anchor_width},
        {"--live-anchor-margin", &live_anchor_margin},
        {"--live-anchor-window", &live_anchor_window},
        {"--live-anchor-min-window", &live_anchor_min_window},
        {"--live-anchor-hold", &live_anchor_hold},
        {"--live-freeze-timeout", &live_freeze_timeout},
        {"--live-sample-hz", &live_sample_hz},
        {"--odf-whitening-strength", &odf_whitening_strength},
    };

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--salience") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--salience needs a file\n");
                return 2;
            }
            salience_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--dump-features") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--dump-features needs a file\n");
                return 2;
            }
            features_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--dump-odf") == 0) {
            dump_odf = true;
            continue;
        }
        if (std::strcmp(argv[i], "--dump-activation") == 0) {
            dump_activation = true;
            continue;
        }
        if (std::strcmp(argv[i], "--activation-reset-horizon") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--activation-reset-horizon needs seconds\n");
                return 2;
            }
            activation_reset_horizon = std::atof(argv[++i]);
            if (!(activation_reset_horizon > 0.0) ||
                !std::isfinite(activation_reset_horizon)) {
                std::fprintf(stderr,
                             "--activation-reset-horizon needs finite seconds > 0\n");
                return 2;
            }
            continue;
        }
        if (std::strcmp(argv[i], "--live-anchor-veto") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--live-anchor-veto needs a file\n");
                return 2;
            }
            live = true;
            live_anchor_veto_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--live") == 0) {
            live = true;
            continue;
        }
        if (std::strcmp(argv[i], "--live-press") == 0) {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "--live-press needs notice_sec and max_presses\n");
                return 2;
            }
            listener.kind = SimulatedListener::Kind::Press;
            listener.notice_sec = std::atof(argv[++i]);
            listener.max_presses = std::atoi(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--live-press-reference") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-press-reference needs a file\n"); return 2; }
            press_reference_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--live-press-schedule") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-press-schedule needs a file\n"); return 2; }
            press_schedule_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--live-downbeat") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-downbeat needs a file\n"); return 2; }
            downbeat_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--live-bars") == 0) {
            live_bars = true;
            continue;
        }
        if (std::strcmp(argv[i], "--bar-latest-path-phase") == 0) {
            bar_latest_path_phase = true;
            continue;
        }
        if (std::strcmp(argv[i], "--bar-phase-switch-cost") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--bar-phase-switch-cost needs a value\n");
                return 2;
            }
            bar_phase_switch_cost = std::atof(argv[++i]);
            if (!(bar_phase_switch_cost >= 0.0)) {
                std::fprintf(stderr,
                             "--bar-phase-switch-cost must be >= 0\n");
                return 2;
            }
            continue;
        }
        if (std::strcmp(argv[i], "--live-activation") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-activation needs a file\n"); return 2; }
            activation_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--live-octave-debounce") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-octave-debounce needs seconds\n"); return 2; }
            online_policy.kind = OnlineOctavePolicy::Kind::Debounce;
            online_policy.seconds = std::atof(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--live-octave-rate-limit") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-octave-rate-limit needs seconds\n"); return 2; }
            online_policy.kind = OnlineOctavePolicy::Kind::RateLimit;
            online_policy.seconds = std::atof(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--live-octave-ban") == 0) {
            online_policy.kind = OnlineOctavePolicy::Kind::TotalBan;
            continue;
        }
        if (std::strcmp(argv[i], "--activation-times") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--activation-times needs a file\n"); return 2; }
            activation_time_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--activation-emit") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--activation-emit needs a file\n"); return 2; }
            activation_emit_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--bar-replay-beats") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--bar-replay-beats needs a file\n"); return 2; }
            bar_replay_beats_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--bar-replay-emit") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--bar-replay-emit needs a file\n"); return 2; }
            bar_replay_emit_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--activation-model-timing") == 0) {
            activation_model_timing = true;
            continue;
        }
        if (std::strcmp(argv[i], "--beat-this-live") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--beat-this-live needs a model\n"); return 2; }
            beat_this_live_path = argv[++i];
            live = true;
            continue;
        }
        if (std::strcmp(argv[i], "--beat-this-live-chunk") == 0 ||
            std::strcmp(argv[i], "--beat-this-live-delay") == 0 ||
            std::strcmp(argv[i], "--beat-this-live-shift") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", argv[i]); return 2; }
            const double value = std::atof(argv[i + 1]);
            if (std::strcmp(argv[i], "--beat-this-live-chunk") == 0) beat_this_live_chunk = value;
            else if (std::strcmp(argv[i], "--beat-this-live-delay") == 0) beat_this_live_delay = value;
            else beat_this_live_shift = value;
            ++i;
            continue;
        }
        if (std::strcmp(argv[i], "--beat-this-live-untuned") == 0) {
            beat_this_live_untuned = true;
            continue;
        }
        if (std::strcmp(argv[i], "--beat-this") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--beat-this needs a model\n"); return 2; }
            beat_this_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--learned") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--learned needs a model\n"); return 2; }
            learned_path = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--live-model") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-model needs a file\n"); return 2; }
            model_paths.emplace_back(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--activation-fps") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--activation-fps needs a value\n"); return 2; }
            activation_fps = std::atof(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--live-lock") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-lock needs a value\n"); return 2; }
            live_lock = std::atof(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--live-release") == 0) {
            if (i + 1 >= argc) { std::fprintf(stderr, "--live-release needs a value\n"); return 2; }
            live_release = std::atof(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--live-seeded") == 0) {
            live = true;
            live_seed = true;
            continue;
        }
        if (std::strcmp(argv[i], "--live-anchor") == 0) {
            live = true;
            live_anchor = true;
            continue;
        }
        if (std::strcmp(argv[i], "--live-no-anchor") == 0) {
            live = true;
            live_anchor = false;
            continue;
        }
        if (std::strcmp(argv[i], "--live-octave-freeze") == 0) {
            live = true;
            live_octave_freeze = true;
            continue;
        }
        if (std::strcmp(argv[i], "--live-margin-abstain") == 0) {
            live = true;
            live_margin_abstain = true;
            continue;
        }
        // Parsed here rather than in the table above because that table's
        // convention is "> 0 means set", and zero is a legitimate switch cost:
        // free switching is the bottom of the sweep and has to be reachable.
        if (std::strcmp(argv[i], "--phase-switch-cost") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--phase-switch-cost needs a value\n");
                return 2;
            }
            phase_switch_cost = std::atof(argv[++i]);
            if (!(phase_switch_cost >= 0.0)) {
                std::fprintf(stderr,
                             "--phase-switch-cost must be >= 0 (inf pins the "
                             "phase, which is the default)\n");
                return 2;
            }
            continue;
        }
        if (std::strcmp(argv[i], "--bpm") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--bpm needs a value\n");
                return 2;
            }
            bpm_hint = std::atof(argv[++i]);
            if (!(bpm_hint > 0.0)) {
                std::fprintf(stderr, "--bpm needs a positive value\n");
                return 2;
            }
            continue;
        }
        if (std::strcmp(argv[i], "--beats") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--beats needs a file\n");
                return 2;
            }
            beats_path = argv[++i];
            continue;
        }

        if (std::strcmp(argv[i], "--live-click-gate") == 0) {
            live_click_gate = true;
            continue;
        }
        if (std::strcmp(argv[i], "--live-anchor-gap-zeros") == 0) {
            live_anchor_gap_zeros = true;
            continue;
        }
        if (std::strcmp(argv[i], "--live-antialias") == 0) {
            live_antialias = true;
            continue;
        }
        if (std::strcmp(argv[i], "--live-level-floor") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--live-level-floor needs dBFS\n");
                return 2;
            }
            char* end = nullptr;
            live_level_floor = std::strtod(argv[++i], &end);
            if (end == argv[i] || *end != 0 || !(live_level_floor < 0.0)) {
                std::fprintf(stderr, "--live-level-floor must be a negative dBFS\n");
                return 2;
            }
            continue;
        }
        if (std::strcmp(argv[i], "--live-click-db") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--live-click-db needs a value\n");
                return 2;
            }
            char* end = nullptr;
            live_click_db = std::strtod(argv[++i], &end);
            if (end == argv[i] || *end != '\0' || !std::isfinite(live_click_db)) {
                std::fprintf(stderr, "--live-click-db must be a finite number\n");
                return 2;
            }
            continue;
        }
        // Signed, unlike every knob in the table below: a gain is as often a cut.
        if (std::strcmp(argv[i], "--live-input-gain-db") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--live-input-gain-db needs a value\n");
                return 2;
            }
            char* end = nullptr;
            live_input_gain_db = std::strtod(argv[++i], &end);
            if (end == argv[i] || *end != '\0' || !std::isfinite(live_input_gain_db)) {
                std::fprintf(stderr, "--live-input-gain-db must be a finite number\n");
                return 2;
            }
            continue;
        }

        bool tempo_matched = false;
        for (const Threshold& knob : tempo_knobs) {
            if (std::strcmp(argv[i], knob.flag) != 0) continue;
            tempo_matched = true;
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", knob.flag);
                return 2;
            }
            if (!nonnegativeFinite(argv[++i], *knob.target)) {
                std::fprintf(stderr, "%s must be a finite, non-negative number\n",
                             knob.flag);
                return 2;
            }
            break;
        }
        if (tempo_matched) continue;

        bool matched = false;
        for (const Threshold& threshold : thresholds) {
            if (std::strcmp(argv[i], threshold.flag) != 0) continue;
            matched = true;
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", threshold.flag);
                return 2;
            }
            if (!nonnegativeFinite(argv[++i], *threshold.target)) {
                std::fprintf(stderr,
                             "%s must be a finite, non-negative number\n",
                             threshold.flag);
                return 2;
            }
            ++calibration_given;
            break;
        }
        if (!matched) positional.push_back(argv[i]);
    }

    const int kCalibrationSize = static_cast<int>(std::size(thresholds));

    // A foreign grid without a foreign scorer would be a lie: the built-in cues
    // are gathered from ODF frames against the tracker's own beats and cannot
    // be recomputed here for someone else's grid, so the metre and phase would
    // still be the original analysis's while the beats printed beside them came
    // from the file.
    if (!beats_path.empty() && salience_path.empty()) {
        std::fprintf(stderr, "--beats replaces the grid the scorer runs on, so it "
                             "needs --salience for that grid too\n");
        return 2;
    }

    if (calibration_given > 0 && salience_path.empty()) {
        std::fprintf(stderr,
                     "the calibration flags only apply with --salience\n");
        return 2;
    }
    // All three or none. They are one calibration: a backend that supplied a
    // range gate in its own units while silently inheriting the cue backend's
    // margins would be judged confident by numbers belonging to a different
    // scorer, and `downbeat_confident` would be a claim about nothing. Half a
    // calibration is the failure this refuses to let anyone make quietly.
    if (calibration_given > 0 && calibration_given < kCalibrationSize) {
        std::fprintf(stderr,
                     "a backend calibration is all %d of --salience-min-range, "
                     "--salience-min-phase-margin and --salience-min-meter-margin, "
                     "or none of them — %d given\n",
                     kCalibrationSize, calibration_given);
        return 2;
    }
    if (odf_whitening_strength > 1.0) {
        std::fprintf(stderr, "--odf-whitening-strength must be in [0, 1]\n");
        return 2;
    }
    if (activation_reset_horizon > 0.0 &&
        (!dump_activation || model_paths.empty())) {
        std::fprintf(stderr,
                     "--activation-reset-horizon requires --dump-activation "
                     "and at least one --live-model\n");
        return 2;
    }
    if (!bar_replay_beats_path.empty() != !bar_replay_emit_path.empty()) {
        std::fprintf(stderr,
                     "--bar-replay-beats and --bar-replay-emit are required together\n");
        return 2;
    }
    if (!bar_replay_beats_path.empty() &&
        (activation_path.empty() || downbeat_path.empty() ||
         activation_emit_path.empty() || activation_time_path.empty() ||
         !activation_model_timing || !live_bars)) {
        std::fprintf(stderr,
                     "bar replay requires --live-activation, --live-downbeat, "
                     "--activation-emit, --activation-times, "
                     "--activation-model-timing and --live-bars\n");
        return 2;
    }

    if (positional.empty() || positional.size() > 2) {
        std::fprintf(stderr,
                     "usage: %s <song.mp3|song.wav|song.flac> [--salience <file>"
                     " [calibration]]\n"
                     "       %s <clip.f32> <sample_rate> [--salience <file>"
                     " [calibration]]\n"
                     "  --bpm <value>      track at this tempo instead of estimating it\n"
                     "  --live             use the causal microphone tracker, not the offline one\n"
                     "  --live-seeded      the same, seeded with the offline tempo\n"
                     "  --live-anchor      the same, holding the octave the activation says\n"
                     "  --live-no-anchor   the same, with that holding turned off\n"
                     "  --live-octave-freeze     hold the last confidently chosen octave\n"
                     "                           while --live-anchor-margin is not met\n"
                     "  --live-freeze-timeout <s>  how long that hold may outlive its anchor\n"
                     "  --live-sample-hz <N>  how often to sample the live series;\n"
                     "                     1 is the default and what everything before\n"
                     "                     the octave-veto work was measured at\n"
                     "  --live-anchor-veto <file> onset close committed_bpm rows\n"
                     "  --live-beat-window <w>    the filter's beat window, in periods\n"
                     "                            (still floored at 1.5 live-ODF hops)\n"
                     "  --live-capture-config 1   configure the live tracker as the C API\n"
                     "                            does for this rate, not from the analysis ODF\n"
                     "  --beat-this-live <onnx>   Beat This! Live step graph as the live front end\n"
                     "                            (tuned tracker unless --beat-this-live-untuned)\n"
                     "  --beat-this-live-chunk N  frames per network call (4)\n"
                     "  --beat-this-live-delay S  release a chunk S after its last frame's time\n"
                     "                            (default: the registered schedule)\n"
                     "  --beat-this-live-shift N  label shift of the checkpoint (1; 3 for Zero)\n"
                     "  --live-margin-abstain    publish nothing while the margin is weak\n"
                     "                           (a diagnostic bound, not a shippable mode)\n"
                     "  --live-activation <file> [--activation-fps N]\n"
                     "                     drive the particle filter from this activation\n"
                     "  --activation-model-timing  replay BeatNet's frame availability\n"
                     "  --activation-reset-horizon <s>\n"
                     "                     reset only recurrent model state at k*s\n"
                     "                     while dumping activation (S0 seam)\n"
                     "  --bar-replay-beats <file> --bar-replay-emit <file>\n"
                     "                     replay shipped BarTracker on this grid (M0a)\n"
                     "  --live-model <file>\n"
                     "                     the core computes the activation itself; repeat\n"
                     "                     the flag to average several checkpoints\n"
                     "  --odf-whitening-strength <0..1>\n"
                     "                     override adaptive whitening for this run\n"
                     "  calibration: --salience-min-range <v> "
                     "--salience-min-phase-margin <v> "
                     "--salience-min-meter-margin <v>\n"
                     "               (all three together, in the backend's own units)\n",
                     argv[0], argv[0]);
        return 2;
    }

    const std::string path = positional[0];
    const bool raw = positional.size() == 2;

    std::vector<float> samples;
    double rate = 0.0;

    if (raw) {
        rate = std::atof(positional[1].c_str());
        if (rate <= 0.0) {
            std::fprintf(stderr, "bad sample rate\n");
            return 2;
        }
        samples = readRaw(path.c_str());
        if (samples.empty()) {
            std::fprintf(stderr, "cannot read %s as raw float32\n", path.c_str());
            return 1;
        }
    } else {
#if defined(TIKTAK_HAVE_DECODE)
        auto decoder = tiktak::decode::Decoder::open(path.c_str());
        if (!decoder) {
            std::fprintf(stderr, "%s is not a WAV, FLAC or MP3 file\n", path.c_str());
            return 1;
        }
        rate = decoder->info().sample_rate;
        samples.reserve(static_cast<std::size_t>(decoder->info().frames));
        std::vector<float> block(65536);
        for (;;) {
            const std::size_t got = decoder->readMono(block.data(), block.size());
            if (got == 0) break;
            samples.insert(samples.end(), block.begin(), block.begin() + got);
        }
        if (samples.empty()) {
            std::fprintf(stderr, "%s decoded to nothing\n", path.c_str());
            return 1;
        }
#else
        std::fprintf(stderr,
                     "this build has no decoder — rebuild with -DTIKTAK_BUILD_DECODE=ON, "
                     "or pass a raw .f32 file and its sample rate\n");
        return 1;
#endif
    }

    // The C++ analyser rather than the C API, so the per-beat cues and the
    // runner-up tempos are reachable. Growing the product API to expose either
    // would be paying for a research need in a header that ships; the parity
    // tools set this precedent already.
    // Before the analysis and not instead of it: the JSON on stdout is what
    // every existing caller reads, and a flag that silently replaced it would
    // make one invocation mean two different things.
    if (!features_path.empty()) {
        std::string error;
        if (!writeFeatures(features_path.c_str(), samples, rate, error)) {
            std::fprintf(stderr, "--dump-features: %s\n", error.c_str());
            return 1;
        }
    }

    tiktak::analysis::OfflineConfig config;
    config.odf.sampleRate = rate;
    // The same clamp tt_odf_config_defaults applies. Without it a file below
    // 32 kHz gets mel bands above its own Nyquist and a different onset
    // function from the one the app would compute — the tool would be
    // measuring a configuration that never ships.
    config.odf.melMaxHz = std::min(16000.0, rate * 0.5);
    if (odf_whitening_strength >= 0.0) {
        config.odf.whiteningStrength = odf_whitening_strength;
    }
    config.find_downbeats = true;
    config.bpm_hint = bpm_hint;
    if (tempo_prior_centre > 0.0) config.tempo.prior_centre_bpm = tempo_prior_centre;
    if (tempo_prior_width > 0.0) config.tempo.prior_width_octaves = tempo_prior_width;
    if (tempo_comb_harmonics > 0.0) {
        config.tempo.comb_harmonics = static_cast<int>(tempo_comb_harmonics);
    }
    if (tempo_comb_decay > 0.0) config.tempo.comb_weight_decay = tempo_comb_decay;
    if (!std::isnan(phase_switch_cost)) {
        config.downbeat.phase_switch_cost = phase_switch_cost;
    }
    tiktak::analysis::OfflineAnalyzer analyzer(config);

#if TIKTAK_HAVE_ML
    // Declared here so it outlives finish(), which is where it runs.
    tiktak::ml::BeatThisSession learned_session;
    if (!learned_path.empty()) {
        if (!beat_this_path.empty()) {
            std::fprintf(stderr, "--learned and --beat-this ask the same model two ways; "
                                 "pick one\n");
            return 2;
        }
        std::vector<unsigned char> model_bytes;
        if (!readBytes(learned_path.c_str(), model_bytes)) {
            std::fprintf(stderr, "cannot read %s\n", learned_path.c_str());
            return 1;
        }
        if (!learned_session.open(learned_path)) {
            std::fprintf(stderr, "%s\n", learned_session.reason().c_str());
            return 1;
        }
        // The model's identity for the grid cache, from its bytes. This tool
        // never caches, but the analyser is given what a shell would give it.
        std::uint64_t model_id = 0xcbf29ce484222325ull;
        for (const unsigned char byte : model_bytes) {
            model_id ^= byte;
            model_id *= 0x100000001b3ull;
        }
        analyzer.setModel(&tiktak::ml::BeatThisSession::runChunk, &learned_session,
                          model_id != 0 ? model_id : 1);
    }
#else
    if (!learned_path.empty()) {
        std::fprintf(stderr, "--learned needs a build with TIKTAK_BUILD_ML=ON\n");
        return 2;
    }
#endif

    // Fed in blocks that are not a multiple of the hop, for the same reason
    // dump_beats does it: a decoder hands over whatever size it likes and the
    // framing must not change the answer.
    constexpr std::size_t kBlock = 4099;
    for (std::size_t pos = 0; pos < samples.size(); pos += kBlock) {
        const std::size_t take = std::min(kBlock, samples.size() - pos);
        analyzer.feed(samples.data() + pos, take);
    }
    const tiktak::analysis::OfflineResult analysis = analyzer.finish();
    std::vector<double> beats = analysis.beats;

    // The causal path, driven over the same file. Fed in the same odd-sized
    // blocks, and read the way the shell reads it: ask for the next beat as
    // soon as it comes within the lookahead, and never revise one already
    // handed out. Scoring anything else would be scoring a tracker that does
    // not exist.
    std::vector<double> live_beats;
    std::vector<double> live_bar_positions;
    std::vector<double> live_bar_meters;
    std::vector<double> live_bar_confident;
    std::vector<double> live_beat_emit;
    std::vector<double> bar_replay_beats;
    std::vector<double> bar_replay_emit;
    std::vector<double> bar_replay_positions;
    std::vector<double> bar_replay_path_positions;
    std::vector<double> bar_replay_meters;
    std::vector<double> bar_replay_confident;
    BeatAudit beat_audit;
    int live_beats_per_bar = 0;
    int live_octave_offset = 0;
    double live_bpm = 0.0;
    double live_confidence = 0.0;
    double live_tempo_spread_octaves = 0.0;
    double live_beat_window_used = 0.0;
    tiktak::tracking::LiveTracker::Stats live_stats;
    std::vector<double> live_times, live_bpms, live_confidences;
    std::vector<double> live_tempo_spreads_octaves;
    std::vector<double> live_share, live_agreement, live_coincidence;
    // `anchor_*` without the `live_` prefix that the *flags* above use, so the
    // series and the knob that shapes it cannot be confused for each other.
    std::vector<double> anchor_bpm, anchor_confidence, anchor_margin;
    AnchorVetoSchedule anchor_veto_schedule;
    if (!live_anchor_veto_path.empty()) {
        std::string complaint;
        if (!readVetoSchedule(live_anchor_veto_path.c_str(), anchor_veto_schedule,
                              complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
    }

    // The whole live path, driven by an activation from outside instead of by
    // the built-in onset function. The same tracker, the same hysteresis and
    // the same publishing rules — only the evidence differs, so the grids that
    // come out are comparable with --live's.
    std::vector<double> activation;
    if (!activation_path.empty()) {
        std::string complaint;
        if (!readSalience(activation_path.c_str(), activation, complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
        live = true;
    }
    if (!press_reference_path.empty()) {
        std::string complaint;
        if (!readSalience(press_reference_path.c_str(), listener.reference,
                          complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
        std::sort(listener.reference.begin(), listener.reference.end());
    }
    if (!press_schedule_path.empty()) {
        // Two columns, time then k, one press per line: what a Press run
        // realised, replayed as the registered controls.
        std::vector<double> flat;
        std::string complaint;
        if (!readSalience(press_schedule_path.c_str(), flat, complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
        if (flat.size() % 2 != 0) {
            std::fprintf(stderr,
                         "--live-press-schedule holds %zu value(s); it is pairs "
                         "of time and k\n", flat.size());
            return 1;
        }
        for (std::size_t i = 0; i + 1 < flat.size(); i += 2) {
            listener.scheduled_time.push_back(flat[i]);
            listener.scheduled_k.push_back(flat[i + 1]);
        }
        listener.kind = SimulatedListener::Kind::Scheduled;
    }
    if (listener.kind == SimulatedListener::Kind::Press &&
        listener.reference.size() < 2) {
        std::fprintf(stderr,
                     "--live-press needs --live-press-reference: the listener "
                     "knows the metrical level and has no other way to\n");
        return 1;
    }

    std::vector<double> downbeat_activation;
    if (!downbeat_path.empty()) {
        std::string complaint;
        if (!readSalience(downbeat_path.c_str(), downbeat_activation, complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
        if (activation_path.empty()) {
            std::fprintf(stderr,
                         "--live-downbeat is the second channel of a cached "
                         "activation and needs --live-activation for the first\n");
            return 1;
        }
        if (downbeat_activation.size() != activation.size()) {
            std::fprintf(stderr,
                         "--live-downbeat has %zu frame(s) against %zu in "
                         "--live-activation; they are two channels of one "
                         "stream and a mismatch is a different recording\n",
                         downbeat_activation.size(), activation.size());
            return 1;
        }
    }
    std::vector<double> activation_emit;
    if (!activation_emit_path.empty()) {
        std::string complaint;
        if (!readSalience(activation_emit_path.c_str(), activation_emit, complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
        if (activation_emit.size() != activation.size()) {
            std::fprintf(stderr,
                         "--activation-emit has %zu times for %zu frames\n",
                         activation_emit.size(), activation.size());
            return 1;
        }
    }
    std::vector<double> activation_frame_times;
    if (!activation_time_path.empty()) {
        std::string complaint;
        if (!readSalience(activation_time_path.c_str(), activation_frame_times,
                          complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
        if (activation_frame_times.size() != activation.size()) {
            std::fprintf(stderr,
                         "--activation-times has %zu times for %zu frames\n",
                         activation_frame_times.size(), activation.size());
            return 1;
        }
    }
    if (!bar_replay_beats_path.empty()) {
        std::string complaint;
        if (!readSalience(bar_replay_beats_path.c_str(), bar_replay_beats,
                          complaint) ||
            !readSalience(bar_replay_emit_path.c_str(), bar_replay_emit,
                          complaint)) {
            std::fprintf(stderr, "%s\n", complaint.c_str());
            return 1;
        }
        if (bar_replay_beats.size() != bar_replay_emit.size()) {
            std::fprintf(stderr,
                         "--bar-replay-emit has %zu blocks for %zu beats\n",
                         bar_replay_emit.size(), bar_replay_beats.size());
            return 1;
        }
        for (std::size_t i = 0; i < bar_replay_emit.size(); ++i) {
            if (!(bar_replay_emit[i] >= 1.0) ||
                std::floor(bar_replay_emit[i]) != bar_replay_emit[i] ||
                (i > 0 && bar_replay_emit[i] < bar_replay_emit[i - 1])) {
                std::fprintf(stderr,
                             "--bar-replay-emit must be nondecreasing positive "
                             "integer block indices\n");
                return 1;
            }
        }
    }
    std::vector<double> model_downbeats;
    // Held by value in a deque rather than a vector: BeatNetWeights owns the
    // storage its member pointers point into, so a vector reallocating on push
    // would leave every earlier set pointing at freed bytes. A deque never
    // moves what it already holds.
    std::deque<tiktak::ml::BeatNetWeights> model_weights;
    std::vector<const tiktak::ml::BeatNetWeights*> model_refs;
    for (const std::string& path : model_paths) {
        std::vector<unsigned char> blob;
        if (!readBytes(path.c_str(), blob)) {
            std::fprintf(stderr, "cannot read %s\n", path.c_str());
            return 1;
        }
        tiktak::ml::BeatNetWeights& weights = model_weights.emplace_back();
        if (!weights.load(blob.data(), blob.size())) {
            std::fprintf(stderr, "%s is not a weight file this build can run\n",
                         path.c_str());
            return 1;
        }
        model_refs.push_back(&weights);
        live = true;
    }
    if (live) {
#if !TIKTAK_HAVE_ML
        if (!beat_this_live_path.empty()) {
            // Not a silent fall back to spectral flux: that would be a
            // different front end reported under this one's name.
            std::fprintf(stderr, "--beat-this-live needs a build with TIKTAK_BUILD_ML=ON\n");
            return 2;
        }
#endif
        tiktak::tracking::LiveConfig live_config;
        live_config.odf = config.odf;
        if (live_capture_config > 0.0) {
            live_config.odf = tiktak::tracking::liveConfigFor(config.odf.sampleRate).odf;
        }
        // Before the explicit flags, so any of them can still override it.
        if (!beat_this_live_path.empty() && !beat_this_live_untuned) {
            tiktak::tracking::tuneForBeatThisLive(live_config);
        }
        if (live_lock > 0.0) live_config.lock_confidence = live_lock;
        if (live_release > 0.0) live_config.release_confidence = live_release;
        if (live_prior_centre > 0.0) {
            live_config.filter.prior_centre_bpm = live_prior_centre;
        }
        if (live_prior_width > 0.0) {
            live_config.filter.prior_width_octaves = live_prior_width;
        }
        if (live_prior_rate > 0.0) live_config.filter.prior_rate = live_prior_rate;
        if (live_observation_gain > 0.0) {
            live_config.filter.observation_gain = live_observation_gain;
        }
        if (live_onset_exponent > 0.0) {
            live_config.filter.onset_exponent = live_onset_exponent;
        }
        if (live_beat_gain > 0.0) live_config.filter.beat_gain = live_beat_gain;
        if (live_roughening > 0.0) {
            live_config.filter.roughening_octaves = live_roughening;
        }
        if (live_regeneration >= 0.0) {
            live_config.filter.regeneration = live_regeneration;
        }
        if (live_beat_window > 0.0) live_config.filter.beat_window = live_beat_window;
        if (live_rng_seed > 0.0) {
            live_config.filter.seed = static_cast<std::uint64_t>(live_rng_seed);
        }
        if (live_particles > 0.0) {
            live_config.filter.particles = static_cast<std::size_t>(live_particles);
        }
        live_config.anchor_tempo = live_anchor;
        if (!live_anchor_veto_path.empty()) {
            live_config.anchor_bpm_resolver = &AnchorVetoSchedule::callback;
            live_config.anchor_bpm_resolver_context = &anchor_veto_schedule;
        } else if (online_policy.kind != OnlineOctavePolicy::Kind::None) {
            // Mutually exclusive: one resolver, and a schedule combined with a
            // live policy would be two policies reported as one.
            live_config.anchor_bpm_resolver = &OnlineOctavePolicy::callback;
            live_config.anchor_bpm_resolver_context = &online_policy;
        }
        if (live_anchor_width > 0.0) {
            live_config.anchor_width_octaves = live_anchor_width;
        }
        if (live_anchor_margin >= 0.0) {
            live_config.anchor_octave_margin = live_anchor_margin;
        }
        live_config.anchor_octave_freeze = live_octave_freeze;
        live_config.bar_tracking = live_bars;
        live_config.bar.use_latest_path_downbeat = bar_latest_path_phase;
        if (!std::isnan(bar_phase_switch_cost)) {
            live_config.bar.resolver.phase_switch_cost = bar_phase_switch_cost;
        }
        if (live_bars) {
            live_config.beat_observer = &BeatAudit::observe;
            live_config.beat_observer_context = &beat_audit;
        }
        live_config.anchor_margin_abstain = live_margin_abstain;
        if (live_freeze_timeout > 0.0) {
            live_config.anchor_freeze_timeout_sec = live_freeze_timeout;
        }
        if (live_anchor_window > 0.0) {
            live_config.activation_tempo.window_sec = live_anchor_window;
        }
        if (live_anchor_min_window > 0.0) {
            live_config.activation_tempo.min_window_sec = live_anchor_min_window;
        }
        if (live_anchor_hold > 0.0) live_config.anchor_octave_hold_sec = live_anchor_hold;
        if (live_anchor_gap_zeros) live_config.activation_tempo.mask_gaps = false;
        live_config.beatnet_input.antialias = live_antialias;
        live_config.beatnet_input.level_floor_dbfs = live_level_floor;
        tiktak::tracking::LiveTracker tracker =
            model_refs.empty()
                ? tiktak::tracking::LiveTracker(live_config)
                : tiktak::tracking::LiveTracker(live_config, model_refs.data(),
                                                model_refs.size());
        tiktak::tracking::BarTracker replay_bar(live_config.bar);
        std::size_t replay_next_beat = 0;
        if (live_seed && analysis.bpm > 0.0) {
            tracker.seedTempo(analysis.bpm);
        }
        // After the seed, deliberately: pinning the period supersedes
        // concentrating the cloud on one, and asking for both should behave as
        // the stronger of the two rather than as an ordering accident.
        if (live_manual_bpm > 0.0) tracker.setManualTempo(live_manual_bpm);

        // A device-sized buffer, not the odd block above. takeBeat only hands
        // over a beat once it is within the lookahead of now, so the polling
        // rate is part of the algorithm: poll every 4099 samples and most
        // beats fall between checks and are simply never played. A real shell
        // polls once per audio callback, and scoring anything slower would be
        // measuring the harness rather than the tracker.
        constexpr double kLookahead = 0.05;
        double now = 0.0;
        const double sample_period =
            live_sample_hz > 0.0 ? 1.0 / live_sample_hz : 1.0;
        double next_sample = sample_period;
        // Our own click, when the run mixes it back in: rendered at the file's
        // rate into the blocks the tracker has yet to hear, exactly where
        // LiveMetronome would have put it with a zero round trip.
        const bool mix_click = !std::isnan(live_click_db);
        tiktak::render::ClickConfig click_config;
        click_config.sample_rate = rate;
        if (mix_click) {
            const double gain = std::pow(10.0, live_click_db / 20.0);
            click_config.downbeat.gain *= gain;
            click_config.beat.gain *= gain;
            click_config.subdivision.gain *= gain;
        }
        tiktak::render::ClickRenderer own_click(click_config);
        const auto poll = [&]() {
            // Before the beats are taken, so a press decided at this instant
            // reaches the grid this instant rather than one block late.
            listener.tick(now, tracker);
            double beat = 0.0;
            // Outside the sampling guard, deliberately. Beats are handed out on
            // the block clock and must not depend on how often the series are
            // read, which is what makes --live-sample-hz observational: the
            // beat list at 50 Hz has to equal the beat list at 1 Hz.
            while (tracker.takeBeat(now, kLookahead, &beat)) {
                live_beats.push_back(beat);
                if (mix_click) own_click.schedule(beat, tiktak::schedule::BeatKind::Beat);
                if (live_click_gate) tracker.gateClick(beat);
                live_beat_emit.push_back(
                    static_cast<double>(beat_audit.block_index));
                // One per beat, in the same order, so the two columns can be
                // read together. -1 is "nothing decided yet", which is a state
                // and not a position.
                live_bar_positions.push_back(
                    static_cast<double>(tracker.barPosition()));
                // The held metre as it stood when this beat was handed out. The
                // final one alone cannot say whether the answer was reached
                // early and kept or arrived on the last bar, and it cannot see
                // a decoder that flickers through every candidate on its way.
                live_bar_meters.push_back(
                    static_cast<double>(tracker.beatsPerBar()));
                live_bar_confident.push_back(tracker.meterConfident() ? 1.0 : 0.0);
            }
            while (replay_next_beat < bar_replay_beats.size() &&
                   bar_replay_emit[replay_next_beat] <=
                       static_cast<double>(beat_audit.block_index)) {
                const long long index =
                    static_cast<long long>(replay_next_beat);
                replay_bar.addBeat(bar_replay_beats[replay_next_beat], index);
                replay_bar.update(now);
                bar_replay_positions.push_back(
                    static_cast<double>(replay_bar.positionOf(index)));
                bar_replay_path_positions.push_back(
                    static_cast<double>(replay_bar.pathPositionOf(index)));
                bar_replay_meters.push_back(
                    static_cast<double>(replay_bar.beatsPerBar()));
                bar_replay_confident.push_back(
                    replay_bar.confident() ? 1.0 : 0.0);
                ++replay_next_beat;
            }
            // The total ban is worded "no octave change after first lock", so
            // the policy needs the publishing state. Latched with the shipped
            // hysteresis and never released: what §7 asks about is whether the
            // tracker has ever settled, not whether it is settled now.
            if (online_policy.kind == OnlineOctavePolicy::Kind::TotalBan &&
                !online_policy.locked &&
                tracker.estimate(now).confidence >= live_config.lock_confidence) {
                online_policy.locked = true;
            }
            if (now >= next_sample) {
                // Which of confidence's three factors is low is the diagnosis,
                // and the product alone cannot say.
                const tiktak::tracking::BeatEstimate e = tracker.estimate(now);
                live_times.push_back(now);
                live_bpms.push_back(e.bpm);
                live_confidences.push_back(e.confidence);
                live_tempo_spreads_octaves.push_back(e.tempo_spread_octaves);
                live_share.push_back(e.cluster_share);
                live_agreement.push_back(e.phase_agreement);
                live_coincidence.push_back(e.onset_coincidence);
                // The anchor's own answer, beside the filter's. Without both,
                // a run at the wrong metrical level cannot say which half of
                // the path chose it — the estimator that re-aims the prior
                // every second, or the filter that was aimed and went
                // elsewhere. Those need opposite work, and the product of the
                // two is all the beat list shows.
                const tiktak::tracking::ActivationTempoEstimate a =
                    tracker.tempoFromActivation();
                anchor_bpm.push_back(a.bpm);
                anchor_confidence.push_back(a.confidence);
                anchor_margin.push_back(a.octave_margin);
                next_sample += sample_period;
            }
        };

#if TIKTAK_HAVE_ML
        tiktak::ml::BeatThisLiveSession live_session;
        if (!beat_this_live_path.empty()) {
            if (!live_session.open(beat_this_live_path)) {
                std::fprintf(stderr, "%s\n", live_session.reason().c_str());
                return 1;
            }
            tiktak::ml::BeatThisLiveConfig front_config;
            front_config.capture_rate = rate;
            front_config.chunk_frames = static_cast<std::size_t>(std::max(1.0, beat_this_live_chunk));
            front_config.label_shift = static_cast<int>(beat_this_live_shift);
            tiktak::ml::BeatThisLiveFrontEnd front(
                front_config, &tiktak::ml::BeatThisLiveSession::runStep, &live_session);
            // The p95 cost of one call, as research/eval/PREREGISTERED_live_vs_zero.md
            // pinned it for beat_this_live (ORT, one i5-9300H core).
            const double step_cost = front_config.chunk_frames >= 4 ? 0.0081 : 0.0096;
            const double delay =
                beat_this_live_delay >= 0.0
                    ? beat_this_live_delay
                    : 512.0 / 22050.0 + step_cost +
                          (std::fabs(rate - 22050.0) < 1e-6 ? 0.0 : 0.020);
            struct Pending { double time, beat, downbeat, release; };
            struct Queue {
                std::deque<Pending> items;
                double shift_sec = 0.0;
                double delay = 0.0;
                std::int64_t chunk = 1;
                std::int64_t frames = 0;       // since the stream (re)started
                static void sink(void* context, double time_sec, double beat, double downbeat) {
                    auto* self = static_cast<Queue*>(context);
                    // A chunk's frames go together, `delay` after the time of
                    // its last frame: the call cannot start before that frame
                    // exists. A frame's own time is its observation time less
                    // the label shift.
                    const std::int64_t index = self->frames++;
                    const std::int64_t last = (index / self->chunk + 1) * self->chunk - 1;
                    const double frame_time = time_sec - self->shift_sec;
                    self->items.push_back(
                        {time_sec, beat, downbeat,
                         frame_time +
                             static_cast<double>(last - index) /
                                 tiktak::ml::BeatThisLiveFrontEnd::kFrameRate +
                             self->delay});
                }
            } queue;
            queue.shift_sec = beat_this_live_shift / tiktak::ml::BeatThisLiveFrontEnd::kFrameRate;
            queue.delay = delay;
            queue.chunk = static_cast<std::int64_t>(front.config().chunk_frames);
            for (std::size_t pos = 0; pos < samples.size(); pos += kLiveBlock) {
                const std::size_t take = std::min(kLiveBlock, samples.size() - pos);
                const double block_start = now;
                now += static_cast<double>(take) / rate;
                ++beat_audit.block_index;
                anchor_veto_schedule.decision_time_sec = now;
                online_policy.decision_time_sec = now;
                if (!front.process(block_start, samples.data() + pos, take, &Queue::sink, &queue)) {
                    live_network_failed = true;
                    queue.frames = 0;          // the front end has reset itself
                }
                while (!queue.items.empty() && queue.items.front().release <= now + 1e-9) {
                    const Pending& p = queue.items.front();
                    if (dump_activation) {
                        live_dump_times.push_back(p.time);
                        live_dump_beat.push_back(p.beat);
                        live_dump_downbeat.push_back(p.downbeat);
                        live_dump_emit.push_back(static_cast<double>(beat_audit.block_index));
                    }
                    if (live_bars) tracker.observe(p.time, p.beat, p.downbeat);
                    else tracker.observe(p.time, p.beat);
                    queue.items.pop_front();
                }
                poll();
            }
            live_network_frames = static_cast<std::size_t>(front.position());
        } else
#endif
        if (!activation.empty()) {
            // Driven by a block clock, not by the frame index, so that this
            // path and the audio path below ask takeBeat the same question at
            // the same moments and differ only in where the evidence came from.
            //
            // The first version of this loop polled once per activation frame
            // and let `now` jump a frame at a time. That is a different
            // cadence from a device's, and takeBeat is sensitive to it: while
            // coasting it hands out one beat per call until it catches up with
            // now + lookahead, so a coarser clock flushes out several beats
            // where a device would have taken one. It inflated the beat count
            // roughly threefold — visible afterwards as beats 50 ms apart,
            // which is the lookahead, not a tempo — without much changing
            // which beats were right. The accuracy measured through it stands;
            // the count of beats emitted through it did not.
            const double frame_sec = 1.0 / activation_fps;
            std::size_t next_frame = 0;
            if (activation_model_timing) {
                // A frame is timestamped at its start but is not available
                // until the model has released it, and the two differ by more
                // than the feature window: the resampler carries a filter delay
                // and the stream buffers whatever does not fill a hop. The
                // analytic form below modelled only the window, released frames
                // early, and failed parity on twenty RWC recordings out of
                // twenty — identical observations at identical timestamps, but
                // a different amount of them accumulated whenever the block
                // clock reached `estimate()` and `takeBeat()`.
                //
                // With --activation-emit the schedule is not modelled at all.
                // It is replayed from what a model fed the same 512-sample
                // blocks actually did. The observation timestamp is still the
                // registered frame time; only availability moves.
                constexpr double kAvailabilityDelay =
                    static_cast<double>(tiktak::ml::BeatNetFeatures::kFrameSize) /
                    tiktak::ml::BeatNetFeatures::kModelRate;
                const bool recorded = !activation_emit.empty();
                const bool recorded_times = !activation_frame_times.empty();
                const auto observation_time = [&](std::size_t frame) {
                    return recorded_times
                               ? activation_frame_times[frame]
                               : static_cast<double>(frame) * frame_sec;
                };
                for (std::size_t pos = 0; pos < samples.size(); pos += kLiveBlock) {
                    const std::size_t take =
                        std::min(kLiveBlock, samples.size() - pos);
                    now += static_cast<double>(take) / rate;
                    ++beat_audit.block_index;
                    anchor_veto_schedule.decision_time_sec = now;
                    online_policy.decision_time_sec = now;
                    while (next_frame < activation.size() &&
                           (recorded
                                ? activation_emit[next_frame] <=
                                      static_cast<double>(beat_audit.block_index)
                                : static_cast<double>(next_frame) * frame_sec +
                                      kAvailabilityDelay <= now)) {
                        if (downbeat_activation.empty()) {
                            tracker.observe(observation_time(next_frame),
                                            activation[next_frame]);
                        } else {
                            const std::size_t gated_before = tracker.stats().gated;
                            tracker.observe(observation_time(next_frame),
                                            activation[next_frame],
                                            downbeat_activation[next_frame]);
                            if (!bar_replay_beats.empty() &&
                                tracker.stats().gated == gated_before) {
                                replay_bar.observe(observation_time(next_frame),
                                                   downbeat_activation[next_frame]);
                            }
                        }
                        ++next_frame;
                    }
                    poll();
                }
            } else {
                const double block_sec = static_cast<double>(kLiveBlock) / rate;
                const double last_sec =
                    static_cast<double>(activation.size()) * frame_sec;
                for (double clock = 0.0; clock < last_sec; clock += block_sec) {
                    ++beat_audit.block_index;
                    anchor_veto_schedule.decision_time_sec = clock;
                    online_policy.decision_time_sec = clock;
                    while (next_frame < activation.size() &&
                           static_cast<double>(next_frame) * frame_sec <= clock) {
                        if (downbeat_activation.empty()) {
                            tracker.observe(
                                static_cast<double>(next_frame) * frame_sec,
                                activation[next_frame]);
                        } else {
                            const std::size_t gated_before = tracker.stats().gated;
                            tracker.observe(
                                static_cast<double>(next_frame) * frame_sec,
                                activation[next_frame],
                                downbeat_activation[next_frame]);
                            if (!bar_replay_beats.empty() &&
                                tracker.stats().gated == gated_before) {
                                replay_bar.observe(
                                    static_cast<double>(next_frame) * frame_sec,
                                    downbeat_activation[next_frame]);
                            }
                        }
                        ++next_frame;
                    }
                    now = clock;
                    poll();
                }
            }
        } else {
            // Scaled a block at a time into a scratch buffer, so the gain touches
            // the tracker's input and nothing the offline analysis above read.
            const bool gained = live_input_gain_db != 0.0;
            const auto live_gain =
                static_cast<float>(std::pow(10.0, live_input_gain_db / 20.0));
            std::vector<float> gained_block(gained || mix_click ? kLiveBlock : 0);
            for (std::size_t pos = 0; pos < samples.size(); pos += kLiveBlock) {
                const std::size_t take = std::min(kLiveBlock, samples.size() - pos);
                anchor_veto_schedule.decision_time_sec =
                    now + static_cast<double>(take) / rate;
                online_policy.decision_time_sec =
                    now + static_cast<double>(take) / rate;
                const float* block = samples.data() + pos;
                if (gained) {
                    for (std::size_t k = 0; k < take; ++k) {
                        gained_block[k] = block[k] * live_gain;
                    }
                    block = gained_block.data();
                }
                if (mix_click) {
                    if (block != gained_block.data()) {
                        std::copy(block, block + take, gained_block.begin());
                    }
                    own_click.mix(now, gained_block.data(), take);
                    block = gained_block.data();
                }
                tracker.process(now, block, take);
                now += static_cast<double>(take) / rate;
                ++beat_audit.block_index;
                poll();
            }
        }
        const tiktak::tracking::BeatEstimate final = tracker.estimate(now);
        live_bpm = final.bpm;
        live_confidence = final.confidence;
        live_tempo_spread_octaves = final.tempo_spread_octaves;
        live_stats = tracker.stats();
        live_beat_window_used = tracker.beatWindow();
        live_beats_per_bar = tracker.beatsPerBar();
        live_octave_offset = tracker.octaveOffset();
        beats = live_beats;
    }

    bool beats_replaced = false;
    const char* beats_source = "tracker";

#if TIKTAK_HAVE_ML
    if (!beat_this_path.empty()) {
        tiktak::ml::BeatThisSession session;
        if (!session.open(beat_this_path)) {
            std::fprintf(stderr, "%s\n", session.reason().c_str());
            return 1;
        }

        const tiktak::dsp::Resampler resampler(rate, tiktak::ml::BeatThisFeatures::kModelRate);
        const std::vector<float> model_audio = resampler.apply(samples.data(), samples.size());

        tiktak::ml::BeatThisFeatures features;
        const std::vector<float> mel =
            features.compute(model_audio.data(), model_audio.size());
        const std::size_t mels = tiktak::ml::BeatThisFeatures::kMels;
        const auto activations = session.run(mel.data(), mel.size() / mels, mels);
        const auto grid = tiktak::ml::pickBeats(activations.beat.data(),
                                                activations.downbeat.data(),
                                                activations.beat.size());
        if (grid.beats.size() < 2) {
            std::fprintf(stderr, "the model found %zu beat(s); a grid needs at least 2\n",
                         grid.beats.size());
            return 1;
        }
        beats = grid.beats;
        model_downbeats = grid.downbeats;
        beats_replaced = true;
        beats_source = "beat_this";
    }
#endif

    if (!beats_path.empty()) {
        std::vector<double> supplied;
        std::string complaint;
        if (!readSalience(beats_path.c_str(), supplied, complaint)) {
            std::fprintf(stderr, "%s: %s\n", beats_path.c_str(), complaint.c_str());
            return 1;
        }
        if (supplied.size() < 2) {
            std::fprintf(stderr, "%s holds %zu beat time(s); a grid needs at least 2\n",
                         beats_path.c_str(), supplied.size());
            return 1;
        }
        // Sorted and strictly increasing, because everything downstream indexes
        // bars by position in this list. An unsorted grid would not fail, it
        // would silently answer about a different piece of music.
        for (std::size_t i = 1; i < supplied.size(); ++i) {
            if (!(supplied[i] > supplied[i - 1])) {
                std::fprintf(stderr,
                             "%s: beat times must strictly increase (%zu: %.17g <= %.17g)\n",
                             beats_path.c_str(), i, supplied[i], supplied[i - 1]);
                return 1;
            }
        }
        beats = supplied;
        beats_replaced = true;
        beats_source = "file";
    }

    std::vector<double> downbeats = analysis.downbeats;
    // The model has its own opinion about bar lines, and when it was the one
    // that found the beats it is the one to ask. The resolver still runs — its
    // metre and margins are what the rest of this tool reports — but the bar
    // lines themselves come from the head that was trained to find them.
    if (!model_downbeats.empty()) downbeats = model_downbeats;
    int beats_per_bar = analysis.beats_per_bar;
    double strength = analysis.downbeat_strength;
    double phase_margin = analysis.downbeat_phase_margin;
    double meter_margin = analysis.downbeat_meter_margin;
    bool confident = analysis.downbeat_confident;

    if (!salience_path.empty()) {
        std::vector<double> salience;
        std::string salience_error;
        if (!readSalience(salience_path.c_str(), salience, salience_error)) {
            std::fprintf(stderr, "%s: %s\n", salience_path.c_str(),
                         salience_error.c_str());
            return 1;
        }
        if (salience.size() != beats.size()) {
            std::fprintf(stderr,
                         "%s holds %zu value(s) but the analysis found %zu beat(s) — "
                         "one number per beat, in beat order\n",
                         salience_path.c_str(), salience.size(), beats.size());
            return 1;
        }
        // The C API offers no way to override the downbeat configuration, so
        // this research seam reaches the resolver directly. All three
        // calibration numbers travel together: the resolver no longer rescales
        // arbitrary backend output, so margins are in the backend's own units
        // and `downbeat_confident` means nothing unless judged by that
        // backend's own thresholds.
        tiktak::analysis::DownbeatConfig db_config;
        db_config.min_salience_range = salience_min_range;
        db_config.min_phase_margin = salience_min_phase;
        db_config.min_meter_margin = salience_min_meter;
        if (!std::isnan(phase_switch_cost)) {
            db_config.phase_switch_cost = phase_switch_cost;
        }
        const tiktak::analysis::DownbeatResult resolved =
            tiktak::analysis::resolveMeter(salience, beats, db_config);
        downbeats = resolved.downbeats;
        beats_per_bar = resolved.beats_per_bar;
        strength = resolved.strength;
        phase_margin = resolved.phase_margin;
        meter_margin = resolved.meter_margin;
        confident = resolved.confident(db_config.min_phase_margin,
                                       db_config.min_meter_margin);
    }

    std::printf("{\n");
    std::printf("  \"path\": \"%s\",\n", escape(path).c_str());
    std::printf("  \"salience_source\": \"%s\",\n",
                salience_path.empty() ? "cues" : "file");
    std::printf("  \"beats_source\": \"%s\",\n",
                beats_source);
    std::printf("  \"grid_source\": \"%s\",\n",
                analysis.source == tiktak::analysis::GridSource::Learned ? "learned" : "onsets");
    std::printf("  \"sample_rate\": %.17g,\n", rate);
    std::printf("  \"duration_sec\": %.17g,\n", static_cast<double>(samples.size()) / rate);
    std::printf("  \"bpm\": %.17g,\n", finiteOrZero(analysis.bpm));
    std::printf("  \"confidence\": %.17g,\n",
                finiteOrZero(analysis.tempo_confidence));
    std::printf("  \"beat_objective_per_beat\": %.9g,\n",
                finiteOrZero(analysis.beat_objective_per_beat));
    std::printf("  \"beats_causal\": %s,\n", live ? "true" : "false");
    if (dump_odf) {
        const std::vector<double>& odf_values = analyzer.odfValues();
        const std::vector<double>& odf_times = analyzer.frameTimes();
        std::printf("  \"odf\": [");
        for (std::size_t i = 0; i < odf_values.size(); ++i) {
            std::printf("%s%.6g", i == 0 ? "" : ",", odf_values[i]);
        }
        std::printf("],\n  \"odf_times\": [");
        for (std::size_t i = 0; i < odf_times.size(); ++i) {
            std::printf("%s%.6f", i == 0 ? "" : ",", odf_times[i]);
        }
        std::printf("],\n");
    }
    if (dump_activation && !model_refs.empty()) {
        // A fresh pass, and fresh state: the tracker's own instance has been
        // run to the end of the file and an LSTM that has already seen it would
        // not answer the same way twice. Whatever the tracker was given, the
        // dump is of the same thing — one checkpoint or the mean of several —
        // so an activation dumped here can be handed back through
        // --live-activation and reproduce the run it came from.
        tiktak::ml::BeatNetActivation activation_pass(rate, model_refs.data(),
                                                      model_refs.size());
        std::vector<double> at, beat_p, downbeat_p, emit, model_resets;
        at.reserve(samples.size() / 441);
        beat_p.reserve(at.capacity());
        downbeat_p.reserve(at.capacity());
        emit.reserve(at.capacity());
        // Fed in the tracker's own 512-sample blocks, not the whole file at
        // once, and each frame is stamped with the block clock it was *released*
        // on rather than the time it describes.
        //
        // Those are not the same instant and the gap is not analytic. A frame
        // cannot exist before its 64 ms window does, but on top of that the
        // resampler carries its own filter delay and the feature stream buffers
        // whatever does not fill a hop. Modelling only the window left the
        // replay releasing frames early, which changed nothing the filter
        // observed and everything about what `estimate()` and `takeBeat()` had
        // accumulated when the block clock reached them: measured on twenty RWC
        // recordings, **none** reproduced the live core, with beat counts off by
        // as much as 116 against 80. Recording the schedule removes the model
        // and the residual with it.
        {
            // A block *index*, not a block time. The first version recorded the
            // clock and printed it at nine significant digits, which is enough
            // to round trip a float and not a double: the seventh boundary is
            // 0.081269841269..., prints as 0.0812698413, and comes back
            // fractionally *larger* than the clock it has to be compared with.
            // One frame then arrives a block late, and on a filter that is a
            // different run — visible as an activation replay whose BPM already
            // disagreed at 0.08 s. An integer has no such edge.
            std::size_t block_index = 0;
            double next_model_reset = activation_reset_horizon;
            for (std::size_t pos = 0; pos < samples.size(); pos += kLiveBlock) {
                const std::size_t take = std::min(kLiveBlock, samples.size() - pos);
                ++block_index;
                activation_pass.process(
                    samples.data() + pos, take,
                    [&](double frame_time) {
                        if (!(activation_reset_horizon > 0.0) ||
                            frame_time < next_model_reset) {
                            return false;
                        }
                        model_resets.push_back(frame_time);
                        do {
                            next_model_reset += activation_reset_horizon;
                        } while (next_model_reset <= frame_time);
                        return true;
                    },
                    [&](double t, double beat, double downbeat) {
                        at.push_back(t);
                        beat_p.push_back(beat);
                        downbeat_p.push_back(downbeat);
                        emit.push_back(static_cast<double>(block_index));
                    });
            }
        }
        const auto series = [](const char* name, const std::vector<double>& values,
                               const char* format) {
            std::printf("  \"%s\": [", name);
            for (std::size_t i = 0; i < values.size(); ++i) {
                std::printf(i == 0 ? "" : ",");
                std::printf(format, values[i]);
            }
            std::printf("],\n");
        };
        // Seventeen digits, because the replay observes at exactly these
        // instants. `BeatNetFeatures::frameTimeSec()` is
        // `(n * 441.0) / 22050.0` — an exact product and one division — while a
        // replay reconstructing `n * (1.0 / 50.0)` multiplies an already
        // rounded 0.02 by n and drifts from it in the last bits. The filter
        // integrates over inter-observation gaps, so that is enough to be a
        // different run, and it was the last of three reasons activation
        // replay could not reproduce the live core.
        series("activation_times", at, "%.17g");
        std::printf("  \"activation_reset_horizon_sec\": %.17g,\n",
                    activation_reset_horizon);
        series("activation_model_resets", model_resets, "%.17g");
        // Which 512-sample block released each frame, counted from one. Handed
        // back through --activation-emit so the replay releases frames when the
        // model did rather than when their timestamps say they begin.
        series("activation_emit", emit, "%.0f");
        // Seventeen, not nine. The note this replaces said BeatNet returns
        // floats and that nine digits round trip a float exactly. Both halves
        // are true and the conclusion is not: `beatnet.hpp` computes
        // `(double)p[0] + (double)p[1]`, scaled by `1 / models`, so what leaves
        // the callback is a genuine double whose value is generally not
        // representable as a float. Nine digits therefore truncated it, the
        // truncation moved the particle weights, and the byte-parity gate on
        // activation replay could not pass — 0 of 20 RWC recordings, with beat
        // counts as far apart as 116 against 74. Seventeen round trips a double.
        series("activation_beat", beat_p, "%.17g");
        series("activation_downbeat", downbeat_p, "%.17g");
    }
    if (live) {
        std::printf("  \"live_bpm\": %.17g,\n", finiteOrZero(live_bpm));
        std::printf("  \"live_confidence\": %.9g,\n", finiteOrZero(live_confidence));
        std::printf("  \"live_tempo_spread_octaves\": %.9g,\n",
                    finiteOrZero(live_tempo_spread_octaves));
        // Beats the tracker decided on but could not play, because by the time
        // it was asked the beat was already behind the clock. Free to report
        // and the only way to tell a tracker that lost the grid from one that
        // found it too late — which look identical in the beat list.
        std::printf("  \"live_frames\": %zu,\n", live_stats.frames);
        std::printf("  \"live_beat_window\": %.17g,\n", live_beat_window_used);
#if TIKTAK_HAVE_ML
        if (!beat_this_live_path.empty()) {
            std::printf("  \"beat_this_live_frames\": %zu,\n", live_network_frames);
            std::printf("  \"beat_this_live_failed\": %s,\n", live_network_failed ? "true" : "false");
            if (dump_activation) {
                const auto dump = [](const char* name, const std::vector<double>& values,
                                     const char* format) {
                    std::printf("  \"%s\": [", name);
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        std::printf(i == 0 ? "" : ",");
                        std::printf(format, values[i]);
                    }
                    std::printf("],\n");
                };
                dump("beat_this_live_times", live_dump_times, "%.17g");
                dump("beat_this_live_beat", live_dump_beat, "%.17g");
                dump("beat_this_live_downbeat", live_dump_downbeat, "%.17g");
                dump("beat_this_live_emit", live_dump_emit, "%.0f");
            }
        }
#endif
        std::printf("  \"live_gated\": %zu,\n", live_stats.gated);
        std::printf("  \"live_beats\": %zu,\n", live_stats.beats);
        std::printf("  \"live_beats_late\": %zu,\n", live_stats.beats_late);
        std::printf("  \"live_anchor_veto_intervals\": %zu,\n",
                    anchor_veto_schedule.intervals.size());
        std::printf("  \"live_anchor_veto_frames\": %zu,\n",
                    anchor_veto_schedule.applied_frames);
        std::printf("  \"live_seeded\": %s,\n", live_seed ? "true" : "false");
        const auto column = [](const char* name, const std::vector<double>& values) {
            std::printf("  \"%s\": [", name);
            for (std::size_t i = 0; i < values.size(); ++i) {
                std::printf("%s%.4g", i == 0 ? "" : ",", values[i]);
            }
            std::printf("],\n");
        };
        const auto exact_column = [](const char* name,
                                     const std::vector<double>& values) {
            std::printf("  \"%s\": [", name);
            for (std::size_t i = 0; i < values.size(); ++i) {
                std::printf("%s%.17g", i == 0 ? "" : ",", values[i]);
            }
            std::printf("],\n");
        };
        column("live_times", live_times);
        column("live_bpms", live_bpms);
        column("live_confidences", live_confidences);
        column("live_tempo_spreads_octaves", live_tempo_spreads_octaves);
        column("live_share", live_share);
        column("live_agreement", live_agreement);
        column("live_coincidence", live_coincidence);
        column("live_anchor_bpm", anchor_bpm);
        column("live_anchor_confidence", anchor_confidence);
        column("live_anchor_margin", anchor_margin);
        // Per beat rather than per sample, and therefore not affected by
        // --live-sample-hz: a bar position belongs to a beat, not to a clock.
        // What the simulated listener did, so the controls can be built from
        // what a Press run actually realised and S2/S3 can be scored without
        // re-deriving either.
        std::printf("  \"live_press_count\": %d,\n", listener.presses);
        std::printf("  \"live_press_refusals\": %d,\n", listener.refusals);
        column("live_press_times", listener.press_time);
        column("live_press_k", listener.press_k);
        column("live_press_accepted", listener.press_accepted);
        std::printf("  \"live_octave_offset\": %d,\n", live_octave_offset);
        std::printf("  \"live_beats_per_bar\": %d,\n", live_beats_per_bar);
        exact_column("live_beat_emit", live_beat_emit);
        exact_column("live_bar_beats_all", beat_audit.beats);
        exact_column("live_bar_emit_all", beat_audit.emit);
        column("live_bar_positions_all", beat_audit.positions);
        column("live_bar_meters_all", beat_audit.meters);
        column("live_bar_confident_all", beat_audit.confident);
        column("live_bar_positions", live_bar_positions);
        column("live_bar_meters", live_bar_meters);
        column("live_bar_confident", live_bar_confident);
        exact_column("bar_replay_beats", bar_replay_beats);
        column("bar_replay_positions", bar_replay_positions);
        column("bar_replay_path_positions", bar_replay_path_positions);
        column("bar_replay_meters", bar_replay_meters);
        column("bar_replay_confident", bar_replay_confident);
    }
    std::printf("  \"beats_per_bar\": %d,\n", beats_per_bar);
    std::printf("  \"downbeat_strength\": %.17g,\n", finiteOrZero(strength));
    std::printf("  \"downbeat_phase_margin\": %.17g,\n",
                finiteOrZero(phase_margin));
    std::printf("  \"downbeat_meter_margin\": %.17g,\n",
                finiteOrZero(meter_margin));
    std::printf("  \"downbeat_confident\": %s,\n", confident ? "true" : "false");
    // The three cues, one value per beat, in the order the beats are printed.
    // Measured on real music the metre is usually right and the phase usually
    // wrong, which is a claim about these numbers; printing them is what lets
    // that be investigated, and what lets cue weights be swept outside the core
    // by recombining them and feeding the result back through --salience.
    printTimes("cue_low", cueColumn(analysis.beat_features, &BeatFeature::low), false);
    printTimes("cue_accent", cueColumn(analysis.beat_features, &BeatFeature::accent), false);
    printTimes("cue_harmony",
               cueColumn(analysis.beat_features, &BeatFeature::harmonic_change), false);

    // Runner-up tempos, strongest first. An octave-away runner-up with a
    // similar strength is the classic ambiguity, and it is the difference
    // between a tracker that is wrong and one that was handed a coin toss.
    std::printf("  \"tempo_candidates\": [");
    tiktak::analysis::TempoCandidate candidates[8];
    const std::size_t found = analyzer.tempoCandidates(candidates, 8);
    for (std::size_t i = 0; i < found; ++i) {
        std::printf("%s{\"bpm\": %.17g, \"strength\": %.17g}", i ? ", " : "",
                    finiteOrZero(candidates[i].bpm),
                    finiteOrZero(candidates[i].strength));
    }
    std::printf("],\n");

    printTimes("beats", beats, false);
    // On the learned path, the bar lines the model's head picked on its own,
    // beside the resolver's: what the research seam used to report, kept so the
    // two can be scored against each other.
    printTimes("model_downbeats", analysis.model_downbeats, false);
    printTimes("downbeats", downbeats, true);
    std::printf("}\n");

    return 0;
}
