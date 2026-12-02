#pragma once



#include "polyphony/Wav.h"
#include "polyphony/SitarNoteEvents.h"
#include <cstddef>
#include <string>
#include <vector>

namespace polyphony {
enum class PerceptualMode { Off, Loudness, Hybrid, Enhanced };
/**
 * @brief Parse Perceptual Mode.
 * @param name Name or identifier.
 * @return Result of parse Perceptual Mode.
 */
PerceptualMode parsePerceptualMode(const std::string& name);
/**
 * @brief Handle perceptual Mode Name.
 * @param mode Mode.
 * @return Result of perceptual Mode Name.
 */
std::string perceptualModeName(PerceptualMode mode);

struct PerceptualSettings {
    PerceptualMode mode=PerceptualMode::Off;
    double loudnessStrength=0.85;
    double maximumBoostDb=4.0;
    double maximumCutDb=2.0;
    double melBlend=0.35;
    double maximumBandDb=4.0;
    double fundamentalBoostDb=2.5;
    double presenceCutDb=2.5;
    double gainRampMs=55.0;
    double minimumEventMs=65.0;
    double minimumDryDb=-53.0;
};
struct PerceptualEventResult {
    double onsetSeconds=0;
    double endSeconds=0;
    double dryWeightedDb=-120;
    double wetWeightedDb=-120;
    double appliedGainDb=0;
    double strongestBandDb=0;
    bool eligible=false;
};
struct PerceptualResult {
    Audio audio;
    std::vector<PerceptualEventResult> events;
};
/**
 * @brief Validate Perceptual Settings.
 * @param settings Settings for the operation.
 */
void validatePerceptualSettings(const PerceptualSettings& settings);



/**
 * @brief Process Perceptual Timbre.
 * @param dry Dry.
 * @param wet Wet.
 * @param onsets Onsets.
 * @param modelFrameMs Model Frame Ms.
 * @param pitchHz Pitch Hz.
 * @param settings Settings for the operation.
 * @return Result of process Perceptual Timbre.
 */
PerceptualResult processPerceptualTimbre(const Audio& dry, const Audio& wet,
    const std::vector<SitarOnset>& onsets, double modelFrameMs,
    double pitchHz, const PerceptualSettings& settings);

/**
 * @brief Handle approximate KWeighted Db.
 * @param audio Input audio.
 * @param begin Begin.
 * @param end End.
 * @return Result of approximate KWeighted Db.
 */
double approximateKWeightedDb(const Audio& audio, std::size_t begin, std::size_t end);
}
