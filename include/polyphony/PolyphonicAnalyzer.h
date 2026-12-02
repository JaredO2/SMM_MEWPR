#pragma once
#include "polyphony/Wav.h"
#include <cstddef>
#include <vector>

namespace polyphony {
struct Config {
    int fftSize=4096;
    int hopSize=512;
    int firstPitch=48;
    int lastPitch=88;
    int maxPolyphony=6;
    int maxStems=16;
    double activationThreshold=0.20;
    double silenceThresholdDb=-45.0;
    double minimumFundamentalRatio=0.10;
    double minimumTrackDurationMs=75.0;


    bool sustainNeuralEvents=false;
    double neuralTailMs=2200.0;
    double neuralReleaseMs=1100.0;
    double neuralHoldFloor=0.45;
    double fundamentalBoost=1.0;
    bool jointHarmonicSeparation=false;
    double jointResidualFloor=0.025;
    double jointTemporalMs=90.0;
};
struct Track {
    int pitchIndex=0;
    double frequencyHz=0.0;
    double totalActivation=0.0;
    std::vector<double> activation;
};
struct Analysis {
    Config config;
    double frameRate=0;
    std::vector<Track> tracks;
    std::vector<double> frameRms;
    double estimatedActiveSeconds=0.0;
};
struct JointEvidence {
    double timeSeconds=0.0;
    int pitchIndex=0;
    double fittedWeight=0.0;
    double fundamentalPeak=0.0;
    double neighborPeak=0.0;
    double spectralConfidence=0.0;
};
struct Reconstruction {
    std::vector<JointEvidence> jointEvidence;
    std::vector<Audio> stems;
    Audio residual;
    Audio mixture;
    double snrDb=0.0;
    double maxAbsoluteError=0.0;
};

/**
 * @brief Analyze.
 * @param input Input.
 * @param config Configuration for the operation.
 * @return Result of analyze.
 */
Analysis analyze(const Audio& input, const Config& config={});



/**
 * @brief Handle reconstruct.
 * @param input Input.
 * @param analysis Analysis.
 * @param workers Workers.
 * @return Result of reconstruct.
 */
Reconstruction reconstruct(const Audio& input, const Analysis& analysis, unsigned workers=0);
/**
 * @brief Handle hz For Pitch.
 * @param pitchIndex Pitch Index.
 * @return Result of hz For Pitch.
 */
double hzForPitch(int pitchIndex);
}
