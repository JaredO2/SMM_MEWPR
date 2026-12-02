#pragma once
#include <string>

namespace polyphony {
struct SitarModelRange {
    double minPitchHz = 0.0;
    double maxPitchHz = 0.0;
    double minLoudnessDb = 0.0;
    double maxLoudnessDb = 0.0;
};
enum class SitarPitchMode { Octave, Clamp };
struct SitarConditioning {
    double audibleHz = 0.0;
    double normalizedModelPitch = 0.0;
    double modelPitchHz = 0.0;
    int octaveShift = 0;
    double correctionSemitones = 0.0;
    bool exactOctaveFit = false;
    double loudnessDbOffset = 0.0;
    bool pitchOutsideRange = false;
};

/**
 * @brief Handle ddsp Normalized Pitch.
 * @param hz Hz.
 * @return Result of ddsp Normalized Pitch.
 */
double ddspNormalizedPitch(double hz);
/**
 * @brief Handle ddsp Normalized Loudness.
 * @param db Db.
 * @return Result of ddsp Normalized Loudness.
 */
double ddspNormalizedLoudness(double db);
/**
 * @brief Choose Sitar Conditioning.
 * @param range Range.
 * @param noteHz Note Hz.
 * @param medianActiveLoudnessDb Median Active Loudness Db.
 * @param pitchMode Pitch Mode.
 * @return Result of choose Sitar Conditioning.
 */
SitarConditioning chooseSitarConditioning(const SitarModelRange& range,
                                          double noteHz, double medianActiveLoudnessDb,
                                          SitarPitchMode pitchMode = SitarPitchMode::Octave);
/**
 * @brief Handle conditioned Loudness.
 * @param range Range.
 * @param plan Plan.
 * @param instantaneousLoudnessDb Instantaneous Loudness Db.
 * @return Result of conditioned Loudness.
 */
double conditionedLoudness(const SitarModelRange& range, const SitarConditioning& plan,
                           double instantaneousLoudnessDb);
/**
 * @brief Handle midi From Stem File Name.
 * @param filename Filename.
 * @return Result of midi From Stem File Name.
 */
int midiFromStemFileName(const std::string& filename);
}
