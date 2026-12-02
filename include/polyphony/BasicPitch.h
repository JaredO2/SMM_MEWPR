#pragma once
#include "polyphony/PolyphonicAnalyzer.h"
#include <cstddef>
#include <cmath>
#include <filesystem>
#include <vector>

namespace polyphony {


inline constexpr int kBasicPitchRate = 22050;
inline constexpr int kBasicPitchInputSamples = 43844;
inline constexpr int kBasicPitchHopSamples = 256;
inline constexpr int kBasicPitchBins = 88;
inline constexpr int kBasicPitchContourBins = 264;
inline constexpr int kBasicPitchMidiOffset = 21;
inline constexpr int kBasicPitchOverlapFrames = 30;
inline constexpr int kBasicPitchWindowStep = kBasicPitchInputSamples - kBasicPitchOverlapFrames*kBasicPitchHopSamples;

struct BasicPitchActivations {
    size_t frames=0;
    std::vector<float> notes;
    std::vector<float> onsets;
    std::vector<float> contours;
    size_t retainedFramesPerWindow=0;
    double sourceDurationSeconds=0.0;
    [[nodiscard]]
    /**
     * @brief Handle frame Seconds.
     * @param i Index.
     * @return Result of frame Seconds.
     */
    double frameSeconds(size_t i) const {
        if(!retainedFramesPerWindow) return i*hopSeconds();
        return (static_cast<double>(i/retainedFramesPerWindow)*kBasicPitchWindowStep
            + static_cast<double>(i%retainedFramesPerWindow)*kBasicPitchHopSamples)/kBasicPitchRate;
    }
    [[nodiscard]]
    /**
     * @brief Handle frame At Seconds.
     * @param seconds Seconds.
     * @return Result of frame At Seconds.
     */
    double frameAtSeconds(double seconds) const {
        if(!retainedFramesPerWindow) return seconds/hopSeconds();
        const double sample=seconds*kBasicPitchRate;
        const double window=std::floor(sample/kBasicPitchWindowStep);
        const double local=sample-window*kBasicPitchWindowStep;
        const double last=(retainedFramesPerWindow-1)*kBasicPitchHopSamples;
        const double within=local<=last?local/kBasicPitchHopSamples:
            retainedFramesPerWindow-1+(local-last)/(kBasicPitchWindowStep-last);
        return window*retainedFramesPerWindow+within;
    }
    [[nodiscard]]
    /**
     * @brief Handle hop Seconds.
     * @return Result of hop Seconds.
     */
    double hopSeconds() const { return static_cast<double>(kBasicPitchHopSamples)/kBasicPitchRate; }
};
struct BasicPitchConfig {
    float frameThreshold=0.30f;
    float onsetThreshold=0.50f;
    double minDurationMs=127.7;
    int gapToleranceFrames=3;
    int minPitch=21;
    int maxPitch=108;
    bool hysteresis=false;
    float continuationThreshold=0.14f;
    int reattackSpacingFrames=5;
};
struct BasicPitchEvent {
    int midiPitch=0;
    double startSeconds=0;
    double endSeconds=0;
    float confidence=0;
};

/**
 * @brief Decode Basic Pitch.
 * @param activations Activations.
 * @param config Configuration for the operation.
 * @return Result of decode Basic Pitch.
 */
std::vector<BasicPitchEvent> decodeBasicPitch(const BasicPitchActivations& activations,
                                              const BasicPitchConfig& config={});
/**
 * @brief Handle project Basic Pitch.
 * @param input Input.
 * @param spectralConfig Spectral Config.
 * @param activations Activations.
 * @param events Note event sequence.
 * @return Result of project Basic Pitch.
 */
Analysis projectBasicPitch(const Audio& input, const Config& spectralConfig,
                           const BasicPitchActivations& activations,
                           const std::vector<BasicPitchEvent>& events);


/**
 * @brief Infer Basic Pitch.
 * @param input Input.
 * @param modelPath Model Path.
 * @return Result of infer Basic Pitch.
 */
BasicPitchActivations inferBasicPitch(const Audio& input, const std::filesystem::path& modelPath);
}
