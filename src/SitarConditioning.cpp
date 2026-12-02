#include "polyphony/SitarConditioning.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <numbers>
#include <limits>
#include <regex>
#include <stdexcept>

namespace polyphony {
/**
 * @brief Handle ddsp Normalized Pitch.
 * @param hz Hz.
 * @return Result of ddsp Normalized Pitch.
 */
double ddspNormalizedPitch(double hz) {
    if (!std::isfinite(hz) || hz <= 0.0) throw std::invalid_argument("Invalid fundamental frequency");
    const double midi = 69.0 + 12.0 * std::log2(hz / 440.0);
    return std::clamp(midi, 0.0, 127.0) / 127.0;
}
/**
 * @brief Handle ddsp Normalized Loudness.
 * @param db Db.
 * @return Result of ddsp Normalized Loudness.
 */
double ddspNormalizedLoudness(double db) {
    if (!std::isfinite(db)) throw std::invalid_argument("Invalid loudness dB");
    return 1.0 + db / 80.0;
}
/**
 * @brief Choose Sitar Conditioning.
 * @param range Range.
 * @param hz Hz.
 * @param medianDb Median Db.
 * @param pitchMode Pitch Mode.
 * @return Result of choose Sitar Conditioning.
 */
SitarConditioning chooseSitarConditioning(const SitarModelRange& range,
                                         double hz, double medianDb,
                                         SitarPitchMode pitchMode) {
    if (!(std::isfinite(range.minPitchHz) && std::isfinite(range.maxPitchHz) &&
          range.minPitchHz > 0 && range.maxPitchHz >= range.minPitchHz &&
          std::isfinite(range.minLoudnessDb) && std::isfinite(range.maxLoudnessDb) &&
          range.maxLoudnessDb >= range.minLoudnessDb &&
          std::isfinite(medianDb) && std::isfinite(hz) && hz > 0))
        throw std::invalid_argument("Invalid DDSP model training bounds or note frequency");

    SitarConditioning result;
    result.audibleHz = hz;
    result.pitchOutsideRange = hz < range.minPitchHz || hz > range.maxPitchHz;







    int bestShift = 0;
    double bestCandidate = hz;
    double bestDistance = std::numeric_limits<double>::infinity();
    const int maxOctaveShift = pitchMode == SitarPitchMode::Octave ? 10 : 0;
    for (int shift = -maxOctaveShift; shift <= maxOctaveShift; ++shift) {
        const double candidate = std::ldexp(hz, shift);
        if (!std::isfinite(candidate) || candidate <= 0.0) continue;
        const double closest = std::clamp(candidate, range.minPitchHz, range.maxPitchHz);
        const double distance = std::abs(std::log2(candidate / closest));
        if (distance < bestDistance - 1e-12 ||
            (std::abs(distance - bestDistance) <= 1e-12 && std::abs(shift) < std::abs(bestShift))) {
            bestDistance = distance;
            bestCandidate = candidate;
            bestShift = shift;
        }
    }
    result.octaveShift = bestShift;
    result.modelPitchHz = std::clamp(bestCandidate, range.minPitchHz, range.maxPitchHz);
    result.exactOctaveFit = bestCandidate >= range.minPitchHz && bestCandidate <= range.maxPitchHz;
    result.correctionSemitones = 12.0 * std::log2(result.modelPitchHz / bestCandidate);
    result.normalizedModelPitch = ddspNormalizedPitch(result.modelPitchHz);



    result.loudnessDbOffset = std::clamp(medianDb, range.minLoudnessDb, range.maxLoudnessDb) - medianDb;
    return result;
}
/**
 * @brief Handle conditioned Loudness.
 * @param range Range.
 * @param plan Plan.
 * @param instantaneousDb Instantaneous Db.
 * @return Result of conditioned Loudness.
 */
double conditionedLoudness(const SitarModelRange& range, const SitarConditioning& plan,
                           double instantaneousDb) {
    return ddspNormalizedLoudness(std::clamp(instantaneousDb + plan.loudnessDbOffset,
                        range.minLoudnessDb, range.maxLoudnessDb));
}
/**
 * @brief Handle midi From Stem File Name.
 * @param filename Filename.
 * @return Result of midi From Stem File Name.
 */
int midiFromStemFileName(const std::string& filename) {

    static const std::regex pattern(R"(^voice_([A-G])(s?)(-?\d+)\.wav$)",std::regex::icase);
    std::smatch match;
    if (!std::regex_match(filename, match, pattern))
        throw std::invalid_argument("Invalid pitch-stem filename: " + filename);
    const std::string notes = "C D EF G A B";
    (void)notes;
    int semitone=0;
    switch (std::toupper(static_cast<unsigned char>(match.str(1)[0]))) {
        case 'C': semitone=0; break; case 'D': semitone=2; break;
        case 'E': semitone=4; break; case 'F': semitone=5; break;
        case 'G': semitone=7; break; case 'A': semitone=9; break;
        case 'B': semitone=11; break; default: throw std::invalid_argument("Bad note");
    }
    if (!match.str(2).empty()) ++semitone;
    const int octave=std::stoi(match.str(3));
    const int midi=(octave+1)*12+semitone;
    if (midi < 0 || midi > 127) throw std::invalid_argument("Pitch outside MIDI range");
    return midi;
}
}
