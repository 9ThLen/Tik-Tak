#include "dsp/resample.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <vector>

#include "dsp/fft.hpp"
#include "support.hpp"

using tiktak::dsp::Fft;
using tiktak::dsp::Resampler;
using tiktak::test::sine;

namespace {

// Energy at a frequency, measured by projecting onto it. Cheaper to read than
// a spectrum and immune to which bin a tone happens to land in.
double energyAt(const std::vector<float>& x, double hz, double rate) {
    double re = 0.0;
    double im = 0.0;
    for (std::size_t n = 0; n < x.size(); ++n) {
        const double t = 2.0 * 3.14159265358979323846 * hz * static_cast<double>(n) / rate;
        re += x[n] * std::cos(t);
        im -= x[n] * std::sin(t);
    }
    return 2.0 * std::sqrt(re * re + im * im) / static_cast<double>(x.size());
}

}  // namespace

TEST(Resampler, ReducesTheRatio) {
    const Resampler r(48000.0, 22050.0);
    EXPECT_EQ(r.up(), 147u);
    EXPECT_EQ(r.down(), 320u);

    const Resampler half(44100.0, 22050.0);
    EXPECT_EQ(half.up(), 1u);
    EXPECT_EQ(half.down(), 2u);
}

TEST(Resampler, TheSameRateIsACopy) {
    const Resampler r(22050.0, 22050.0);
    const auto in = sine(1000, 440.0, 22050.0);
    const auto out = r.apply(in.data(), in.size());
    ASSERT_EQ(out.size(), in.size());
    for (std::size_t i = 0; i < in.size(); ++i) EXPECT_FLOAT_EQ(out[i], in[i]);
}

TEST(Resampler, LengthFollowsTheRatio) {
    const Resampler r(48000.0, 22050.0);
    EXPECT_EQ(r.outputLength(48000), 22050u);
    EXPECT_EQ(r.outputLength(0), 0u);
    const Resampler half(44100.0, 22050.0);
    EXPECT_EQ(half.outputLength(1000), 500u);
}

TEST(Resampler, KeepsATonePassingThrough) {
    // Amplitude and frequency both survive. A resampler that got its gain wrong
    // would still look fine on a spectrogram and would quietly rescale every
    // feature a model reads.
    const Resampler r(48000.0, 22050.0);
    for (double hz : {110.0, 440.0, 1000.0, 4000.0}) {
        const auto in = sine(48000, hz, 48000.0);
        const auto out = r.apply(in.data(), in.size());
        ASSERT_EQ(out.size(), 22050u);

        // Skip the filter's settling at each edge.
        const std::vector<float> middle(out.begin() + 2000, out.end() - 2000);
        EXPECT_NEAR(energyAt(middle, hz, 22050.0), 1.0, 0.03) << hz << " Hz";
    }
}

TEST(Resampler, StopsWhatWouldOtherwiseFoldBack) {
    // The whole reason this class exists. A 16 kHz tone cannot exist below
    // 11025 Hz, so decimating without a filter puts it at 22050 - 16000 =
    // 6050 Hz, right in the middle of the music.
    const Resampler r(48000.0, 22050.0);
    const auto in = sine(48000, 16000.0, 48000.0);
    const auto out = r.apply(in.data(), in.size());
    const std::vector<float> middle(out.begin() + 2000, out.end() - 2000);

    const double alias = energyAt(middle, 22050.0 - 16000.0, 22050.0);
    EXPECT_LT(alias, 0.01) << "a 16 kHz tone folded back at " << alias;
}

TEST(Resampler, LinearInterpolationWouldHaveFailedThatTest) {
    // Stated as a test rather than a comment, so the claim in the header is
    // checked: this is what the shortcut actually does with the same input.
    const auto in = sine(48000, 16000.0, 48000.0);
    std::vector<float> naive(22050);
    const double ratio = 48000.0 / 22050.0;
    for (std::size_t n = 0; n < naive.size(); ++n) {
        const double position = static_cast<double>(n) * ratio;
        const auto i = static_cast<std::size_t>(position);
        const double fraction = position - static_cast<double>(i);
        naive[n] = i + 1 < in.size()
                       ? static_cast<float>(in[i] + fraction * (in[i + 1] - in[i]))
                       : in[i];
    }
    const std::vector<float> middle(naive.begin() + 2000, naive.end() - 2000);
    EXPECT_GT(energyAt(middle, 22050.0 - 16000.0, 22050.0), 0.1);
}

TEST(Resampler, SilenceStaysSilent) {
    const Resampler r(44100.0, 22050.0);
    const std::vector<float> quiet(4410, 0.0f);
    const auto out = r.apply(quiet.data(), quiet.size());
    for (float v : out) EXPECT_FLOAT_EQ(v, 0.0f);
}

TEST(Resampler, DoesNotShiftTheSignalInTime) {
    // A resampler that forgets its filter's group delay puts every onset half a
    // filter late — 65 ms at this ratio, which is a third of a beat at 120 BPM
    // and would look like a tracker that drags.
    const Resampler r(44100.0, 22050.0);
    std::vector<float> impulse(4410, 0.0f);
    impulse[2000] = 1.0f;

    const auto out = r.apply(impulse.data(), impulse.size());
    std::size_t peak = 0;
    for (std::size_t n = 1; n < out.size(); ++n) {
        if (std::fabs(out[n]) > std::fabs(out[peak])) peak = n;
    }
    EXPECT_NEAR(static_cast<double>(peak), 1000.0, 1.0);
}

TEST(Resampler, HandlesNothing) {
    const Resampler r(48000.0, 22050.0);
    EXPECT_TRUE(r.apply(nullptr, 0).empty());
    const std::vector<float> one(1, 1.0f);
    EXPECT_EQ(r.apply(one.data(), one.size()).size(), r.outputLength(1));
}

// ------------------------------------------------------------- streaming ----

namespace {

// Uneven blocks, so no output ever lines up with a block edge by luck.
std::vector<float> streamed(tiktak::dsp::StreamingResampler& r, const std::vector<float>& x) {
    static constexpr std::size_t kBlocks[] = {1, 7, 480, 1024, 3, 333, 2048, 64};
    std::vector<float> out;
    std::vector<float> scratch;
    std::size_t next = 0;
    for (std::size_t i = 0; i < x.size(); ++next) {
        const std::size_t n = std::min(kBlocks[next % 8], x.size() - i);
        scratch.assign(r.maxOutput(n), 0.0f);
        const std::size_t made = r.process(x.data() + i, n, scratch.data());
        EXPECT_LE(made, scratch.size());
        out.insert(out.end(), scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(made));
        i += n;
    }
    return out;
}

std::vector<float> busy(double rate, double seconds) {
    std::vector<float> x = tiktak::test::clickTrack(127.0, seconds, rate);
    const std::vector<float> tone = sine(x.size(), 3100.0, rate, 0.2f);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += tone[i];
    return x;
}

}  // namespace

// The live path's resampler is the file path's, a block at a time: the same
// sum over the same taps in the same order. So not close — equal, wherever the
// whole-signal version had every input it needed, which is all but the last
// half millisecond.
TEST(StreamingResampler, AgreesWithTheWholeSignalBitForBit) {
    for (const double rate : {48000.0, 44100.0, 22050.0}) {
        const std::vector<float> x = busy(rate, 2.0);
        const std::vector<float> whole = Resampler(rate, 22050.0).apply(x.data(), x.size());
        tiktak::dsp::StreamingResampler r(rate, 22050.0);
        const std::vector<float> got = streamed(r, x);
        ASSERT_LE(got.size(), whole.size()) << rate;
        EXPECT_LT(whole.size() - got.size(), 40u) << rate;
        for (std::size_t i = 0; i < got.size(); ++i) {
            ASSERT_EQ(got[i], whole[i]) << rate << " Hz, sample " << i;
        }
    }
}

TEST(StreamingResampler, ResetForgetsWhatCameBefore) {
    const std::vector<float> x = busy(48000.0, 0.5);
    tiktak::dsp::StreamingResampler r(48000.0, 22050.0);
    const std::vector<float> first = streamed(r, x);
    r.reset();
    EXPECT_EQ(streamed(r, x), first);
}
