#include "polyphony/ContinuousNoiseOLA.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace polyphony {
namespace {
constexpr std::size_t kBands = 65;
constexpr std::size_t kFirSize = (kBands - 1) * 2;
constexpr std::size_t kGroupDelay = (kFirSize - 1) / 2 - 1;



/**
 * @brief Create White Noise.
 * @param count Count.
 * @param seed Seed.
 * @return Result of make White Noise.
 */
std::vector<float> makeWhiteNoise(std::size_t count, std::uint32_t seed) {
    std::vector<float> noise(count);
    auto state = seed == 0 ? std::uint32_t{1} : seed;
    for (auto& value : noise) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;

        value = (static_cast<float>(state & 0x00ffffffu) / 8388608.0f) - 1.0f;
    }
    return noise;
}


/**
 * @brief Create Impulse.
 * @param magnitudes Magnitudes.
 * @return Result of make Impulse.
 */
std::array<float, kFirSize> makeImpulse(const std::vector<float>& magnitudes) {
    if (magnitudes.size() != kBands)
        throw std::invalid_argument("Continuous noise: expected exactly 65 noise bands");
    constexpr double pi = std::numbers::pi;
    static const auto basis = [] {
        std::array<std::array<double, kBands - 2>, kFirSize> table{};
        for (std::size_t t = 0; t < kFirSize; ++t)
            for (std::size_t k = 1; k < kBands - 1; ++k)
                table[t][k-1] = 2.0 * std::cos(2.0 * pi * t * k / kFirSize);
        return table;
    }();
    std::array<float, kFirSize> impulse{};
    for (std::size_t t = 0; t < kFirSize; ++t) {
        double sum = static_cast<double>(magnitudes[0]) +
                     static_cast<double>(magnitudes[kBands - 1]) * ((t & 1u) ? -1.0 : 1.0);
        for (std::size_t k = 1; k < kBands - 1; ++k)
            sum += static_cast<double>(magnitudes[k]) * basis[t][k-1];
        const double zeroPhaseHann = 0.5 * (1.0 + std::cos(2.0 * pi * t / kFirSize));

        impulse[(t + kFirSize / 2) % kFirSize] =
            static_cast<float>((sum / kFirSize) * zeroPhaseHann);
    }
    return impulse;
}
}

/**
 * @brief Initialize ContinuousNoiseOLA.
 * @param hopSamples Hop Samples.
 * @param sampleRate Sample rate in Hz.
 * @param seed Seed.
 */
ContinuousNoiseOLA::ContinuousNoiseOLA(std::size_t hopSamples, unsigned sampleRate,
                                     std::uint32_t seed)
    : hop_(hopSamples), sampleRate_(sampleRate), seed_(seed) {
    if (hop_ < 8 || hop_ > 8192 || sampleRate_ == 0)
        throw std::invalid_argument("Continuous noise: invalid hop or sample rate");
}

/**
 * @brief Render.
 * @param frames Audio frame count.
 * @param controlSmoothMs Control Smooth Ms.
 * @return Result of render.
 */
std::vector<float> ContinuousNoiseOLA::render(
    const std::vector<std::vector<float>>& frames, double controlSmoothMs) const {
    if (!std::isfinite(controlSmoothMs) || controlSmoothMs < 0 || controlSmoothMs > 2000)
        throw std::invalid_argument("Continuous noise: smoothing must be in [0,2000] ms");
    if (frames.size() > std::numeric_limits<std::size_t>::max() / hop_)
        throw std::overflow_error("Continuous noise: output length overflow");
    const std::size_t totalSamples = frames.size() * hop_;
    if (totalSamples == 0) return {};

    const std::size_t windowSize = 2 * hop_;
    std::vector<double> accumulator(totalSamples, 0.0);
    std::vector<double> normalizer(totalSamples, 0.0);
    const auto white = makeWhiteNoise(totalSamples + 2 * kFirSize, seed_);
    std::vector<double> window(windowSize);
    for (std::size_t n = 0; n < windowSize; ++n) {
        const double angle = std::numbers::pi * (n + 0.5) / windowSize;
        const double s = std::sin(angle);
        window[n] = s * s;
    }

    const double frameMs = 1000.0 * static_cast<double>(hop_) / sampleRate_;
    const double alpha = controlSmoothMs <= 0 ? 1.0 :
                         (1.0 - std::exp(-frameMs / controlSmoothMs));
    std::vector<float> smooth(kBands, 0.0f);
    bool previousActive = false;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const bool active = !frames[i].empty();
        if (active && frames[i].size() != kBands)
            throw std::invalid_argument("Continuous noise: expected 65 bands per active frame");
        if (active) {
            for (const float value : frames[i])
                if (!std::isfinite(value))
                    throw std::invalid_argument("Continuous noise: non-finite noise control");
            if (!previousActive) {
                smooth = frames[i];
            } else {
                for (std::size_t k = 0; k < kBands; ++k)
                    smooth[k] = static_cast<float>((1.0 - alpha) * smooth[k] +
                                                 alpha * frames[i][k]);
            }
        } else {
            std::fill(smooth.begin(), smooth.end(), 0.0f);
        }
        previousActive = active;

        const auto impulse = makeImpulse(smooth);

        const std::int64_t start = static_cast<std::int64_t>(i * hop_) -
                                   static_cast<std::int64_t>(hop_ / 2);
        for (std::size_t offset = 0; offset < windowSize; ++offset) {
            const auto sample = start + static_cast<std::int64_t>(offset);
            if (sample < 0 || static_cast<std::size_t>(sample) >= totalSamples)
                continue;
            const double weight = window[offset];


            const std::size_t base = static_cast<std::size_t>(sample) +
                                     kFirSize + kGroupDelay;
            double filtered = 0.0;
            for (std::size_t tap = 0; tap < kFirSize; ++tap)
                filtered += static_cast<double>(impulse[tap]) * white[base - tap];
            const std::size_t index = static_cast<std::size_t>(sample);
            accumulator[index] += weight * filtered;
            normalizer[index] += weight;
        }
    }

    std::vector<float> output(totalSamples);
    for (std::size_t n = 0; n < totalSamples; ++n)
        if (normalizer[n] > 1e-12)
            output[n] = static_cast<float>(accumulator[n] / normalizer[n]);
    return output;
}
}
