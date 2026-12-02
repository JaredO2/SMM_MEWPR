#include "polyphony/SitarConditioning.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace polyphony;
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main() {
    assert(std::abs(ddspNormalizedPitch(440.0)-69.0/127.0)<1e-10);
    assert(std::abs(ddspNormalizedLoudness(-40.0)-0.5)<1e-10);
    assert(midiFromStemFileName("voice_C4.wav")==60);
    assert(midiFromStemFileName("voice_Cs4.wav")==61);
    assert(midiFromStemFileName("voice_G4.wav")==67);
    assert(midiFromStemFileName("voice_As3.wav")==58);
    assert(midiFromStemFileName("voice_B-1.wav")==11);
    const SitarModelRange r{200.0, 600.0, -60.0, -22.0};
    const auto high=chooseSitarConditioning(r, 880.0, -69.0);
    assert(high.pitchOutsideRange);
    assert(high.audibleHz==880.0);
    assert(std::abs(high.normalizedModelPitch-ddspNormalizedPitch(440.0))<1e-10);
    assert(high.octaveShift == -1);
    assert(high.exactOctaveFit);
    assert(std::abs(high.loudnessDbOffset-9.0)<1e-10);
    assert(std::abs(conditionedLoudness(r, high, -69.0)-ddspNormalizedLoudness(-60.0))<1e-10);
    const auto inside=chooseSitarConditioning(r, 440.0, -35.0);
    assert(!inside.pitchOutsideRange);
    assert(std::abs(inside.normalizedModelPitch-ddspNormalizedPitch(440.0))<1e-10);
    assert(inside.loudnessDbOffset==0.0);


    const SitarModelRange sitar{181.306, 321.55, -42.9586, -25.7386};
    struct Case { const char* filename; int expectedOctaves; double modelHz; bool exact; };
    const Case cases[] = {
        {"voice_As2.wav", +1, 233.081881, true},
        {"voice_As3.wav",  0, 233.081881, true},
        {"voice_As4.wav", -1, 233.081881, true},
        {"voice_As5.wav", -2, 233.081881, true},
        {"voice_C3.wav", +1, 261.625565, true},
        {"voice_C4.wav",  0, 261.625565, true},
        {"voice_C5.wav", -1, 261.625565, true},
        {"voice_C6.wav", -2, 261.625565, true},
        {"voice_D4.wav",  0, 293.664768, true},
        {"voice_Ds4.wav", 0, 311.126984, true},
        {"voice_F3.wav",  0, 181.306000, false},
        {"voice_F4.wav", -1, 181.306000, false},
        {"voice_G4.wav", -1, 196.000000, true},
        {"voice_G5.wav", -2, 196.000000, true},
        {"voice_Gs2.wav",+1, 207.652349, true},
        {"voice_Gs3.wav", 0, 207.652349, true},
        {"voice_Gs4.wav",-1, 207.652349, true},
    };
    int exactCount = 0;
    for (const auto& item : cases) {
        const auto midi = midiFromStemFileName(item.filename);
        const double audible = 440.0 * std::pow(2.0, (midi - 69) / 12.0);
        const auto result = chooseSitarConditioning(sitar, audible, -35.0);
        assert(result.audibleHz == audible);
        assert(result.octaveShift == item.expectedOctaves);
        assert(std::abs(result.modelPitchHz - item.modelHz) < 0.001);
        assert(result.exactOctaveFit == item.exact);
        if (result.exactOctaveFit) ++exactCount;
        assert(result.modelPitchHz >= sitar.minPitchHz);
        assert(result.modelPitchHz <= sitar.maxPitchHz);
    }
    assert(exactCount == 15);

    const auto oldStyle = chooseSitarConditioning(sitar, 932.327523, -35.0,
                                                   SitarPitchMode::Clamp);
    assert(oldStyle.octaveShift == 0);
    assert(std::abs(oldStyle.modelPitchHz - sitar.maxPitchHz) < 1e-10);
    assert(!oldStyle.exactOctaveFit);
    std::cout << "Sitar conditioning tests passed\n";
}
