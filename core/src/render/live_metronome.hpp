#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "render/click.hpp"
#include "render/click_canceller.hpp"
#include "tracking/live.hpp"

namespace tiktak::render {

struct LiveMetronomeConfig {
    tracking::LiveConfig tracker;
    ClickConfig click;

    // The measured round trip: how long after a sample is submitted to the
    // output it comes back through the input. `tiktak measure` on the harness
    // reports exactly this number, and on the phone it is what the calibration
    // screen finds.
    //
    // One number, not two, and this is why: the tracker's clock is the capture
    // stream's, in which a sound in the room appears one input latency after it
    // happened, and a click submitted now is heard one output latency from now.
    // Only the sum ever appears in the arithmetic — see roundTripSec below.
    double round_trip_sec = 0.0;

    // How far ahead of a beat a click has to be handed over. The click renders
    // in whatever buffer contains its sample, so this only has to cover the
    // time between one output callback and the next.
    double lookahead_sec = 0.05;

    // Whether the microphone can hear the click at all. On a loudspeaker it
    // can, and each click is gated out of the tracker's input so that it does
    // not lock onto itself. Through headphones it cannot, and the gate would
    // only blind the tracker to the music around exactly the beats it
    // predicted — about a quarter of all frames at 120 BPM with the learned
    // front end. The shell knows which it is; this class cannot.
    bool gate_own_clicks = true;

    // Take each click out of what the tracker hears, instead of withholding the
    // frames around it. The gate costs the music's own beat; this keeps it. See
    // render::ClickCanceller. Off: so far it has only been run in a digital
    // loop, never through a speaker and a room. Independent of the gate, and
    // meant to be used without it.
    //
    // It needs a round trip longer than one buffer plus `canceller.before_sec`,
    // because a click is predicted from what was already played, and it needs
    // capture and click at one sample rate.
    bool subtract_own_clicks = false;
    // Its sample rate and round trip are taken from the fields above.
    ClickCancellerConfig canceller;

    // With subtraction on: still gate a click that has the room to itself.
    // Subtraction leaves a little of every click, and once the music stops that
    // little is all there is to hear; in a digital loop a tracker went on
    // confirming its own beat off a click 50 dB down. An empty room has no beat
    // to lose, so gating there is free, and the gate is held for
    // `alone_gate_sec` after the click, long enough for its reverberation to
    // die away as well. See ClickCanceller::alone().
    //
    // But it always ends `alone_listen_sec` before the next click is due. What
    // tells a tracker that the room has emptied is hearing it, and the gate
    // withholds exactly that. Held for 350 ms whatever the tempo, it covered
    // every one of BeatNet's 64 ms frames from about 140 BPM up: the tracker
    // then heard nothing, kept the confidence it had, which was above the one
    // it lets go at, and clicked on. 130 ms leaves three of those frames, the
    // last of the beat, where the click's own reverberation has had longest to
    // die away.
    //
    // Measured in a digital loop, on a drum pattern that stops, six seeds at
    // each of 125 and 160 BPM, straight back and through a synthetic room. At
    // 130 ms the last click came 18 to 30 s after the music in all 24 runs,
    // where a silent click's comes at about 22. With no listening time 7 of
    // the 24 were still clicking a minute on. At 190 ms the last click came up
    // to 35 s after, and at 250 ms one of the 24 was still clicking.
    bool gate_when_alone = true;
    double alone_gate_sec = 0.35;
    double alone_listen_sec = 0.13;

    // The tracker's evidence comes from outside, through observe(), and
    // capture() no longer feeds it. For a learned front end whose network is
    // too slow for the audio thread — Beat This! Live, milliseconds a frame —
    // run by the shell on a worker: capture() still subtracts our own click
    // and hands the cleaned audio to the heard observer, which is where that
    // worker takes it from, and the observations come back through observe()
    // on the audio thread, where the tracker lives.
    bool external_front_end = false;

    bool valid() const;
};

// The microphone metronome: listens to the room and clicks on its beat.
//
// Composed here rather than in each shell for the same reason render::Metronome
// is — what happens between getting a buffer and returning one has to be the
// same everywhere. The shells differ only in how they obtain the two streams,
// which on some platforms is one callback and on others two.
//
// The latency arithmetic is the whole substance of this class and it is worth
// stating plainly, because it is the part a shell would get wrong:
//
//   The tracker predicts a beat at time `b` in the capture stream's clock. A
//   room event at physical time T appears there at T + input latency, so the
//   beat is physically at b - input. For the click to be *heard* then, it must
//   be submitted one output latency earlier still: at b - input - output, which
//   is b - round trip. That is the only place either latency appears, and only
//   their sum does.
//
//   Our own click is then heard by the microphone at exactly `b` again — the
//   round trip cancels — so the window gated out of the tracker's input is the
//   predicted beat itself, with no arithmetic at all.
//
// Real-time safe: capture() and process() allocate nothing and read no clock.
class LiveMetronome {
public:
    explicit LiveMetronome(const LiveMetronomeConfig& config);
    // On the learned front end: one BeatNet checkpoint, or several averaged.
    // The weights are the caller's and must outlive the metronome. All or
    // none, as tracking::LiveTracker decides — a bad entry leaves it on
    // spectral flux, and usingModel() is how to tell.
    LiveMetronome(const LiveMetronomeConfig& config,
                  const ml::BeatNetWeights* const* weights, std::size_t count);

    bool usingModel() const { return tracker_.usingModel(); }

    const LiveMetronomeConfig& config() const { return config_; }

    void start();
    void stop();
    void silence();
    bool running() const { return running_; }

    // Captured audio. `stream_time_sec` is the time of samples[0].
    void capture(double stream_time_sec, const float* samples, std::size_t n);

    // One observation from an external front end (see external_front_end):
    // the probability of a beat and of a bar line at `time_sec`, in the
    // capture clock. Call from the thread that calls process().
    void observe(double time_sec, double beat, double downbeat) {
        tracker_.observe(time_sec, beat, downbeat);
    }

    // The output callback. Mixes into `out` — it does not clear it.
    void process(double stream_time_sec, float* out, std::size_t frames);

    tracking::BeatEstimate estimate(double now_sec) const { return tracker_.estimate(now_sec); }

    // Every beat the tracker hands to the click, in the tracker's clock, called
    // on the audio thread as it is taken, whether or not its click still fits.
    // For a harness that has to know what was played and when: it must neither
    // block nor allocate. Null turns it off.
    using BeatObserver = void (*)(void* context, double beat_sec);
    void setBeatObserver(BeatObserver observer, void* context) {
        observer_ = observer;
        observer_context_ = context;
    }

    // What the tracker was handed for each captured block: the room as heard,
    // or with our own click taken out of it when subtraction is on. For a
    // harness that records it; the same rules as the beat observer.
    using HeardObserver = void (*)(void* context, double stream_time_sec, const float* samples,
                                   std::size_t n);
    void setHeardObserver(HeardObserver observer, void* context) {
        heard_observer_ = observer;
        heard_context_ = context;
    }

    // Hands the tracker a tempo to start from: an offline analysis of the same
    // song, or one the user typed.
    void seedTempo(double bpm, double spread_octaves = 0.05) {
        tracker_.seedTempo(bpm, spread_octaves);
    }

    // Manual mode: the tempo is the user's and the room is asked only where the
    // beat falls. Nothing is played until it has answered; after that the click
    // holds the tempo whatever the room does. Zero goes back to tracking the
    // tempo too. See tracking::LiveTracker::setManualTempo.
    void setManualTempo(double bpm) { tracker_.setManualTempo(bpm); }
    double manualTempo() const { return tracker_.manualTempo(); }

    // Manual mode, still listening for something to fall in with, and how
    // concentrated the room's onsets are at one phase so far — the meter a UI
    // shows behind that.
    bool waiting() const { return tracker_.waiting(); }
    double syncStrength() const { return tracker_.syncStrength(); }

    struct Stats {
        std::size_t beats = 0;              // clicks scheduled on tracked beats
        std::size_t beats_late = 0;         // beats predicted too late to play
        std::size_t clicks_late = 0;
        std::size_t clicks_overflowed = 0;
        std::size_t voices_stolen = 0;
        std::size_t discontinuities = 0;    // output buffers out of sequence
        std::size_t capture_discontinuities = 0;
        std::size_t gated = 0;              // frames withheld, our own click
        std::size_t clicks_alone = 0;       // clicks gated only because the room was empty

        bool clean() const;
    };

    Stats stats() const;

    // The click canceller's own account, all zeros when it is off.
    ClickCanceller::Stats subtraction() const { return canceller_.stats(); }

private:
    LiveMetronomeConfig config_;
    tracking::LiveTracker tracker_;
    ClickRenderer click_;

    // How long after a click that has the room to itself the tracker is kept
    // from listening.
    double aloneGateSec(double beat_sec, double now_sec) const;

    bool running_ = false;
    std::size_t beats_ = 0;
    std::size_t clicks_alone_ = 0;
    bool has_last_beat_ = false;
    double last_beat_sec_ = 0.0;
    BeatObserver observer_ = nullptr;
    void* observer_context_ = nullptr;
    HeardObserver heard_observer_ = nullptr;
    void* heard_context_ = nullptr;

    ClickCanceller canceller_;
    std::vector<float> scratch_;    // one chunk of click, or of cleaned capture
    std::uint32_t polarity_ = 0x9E3779B9u;   // which way up the next click goes
};

}  // namespace tiktak::render
