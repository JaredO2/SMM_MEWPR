#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace polyphony {
/**
 * @brief Handle smooth Sitar Rms.
 * @param raw Raw.
 * @param frameMs Frame Ms.
 * @param attackMs Attack Ms.
 * @param releaseMs Release Ms.
 * @return Result of smooth Sitar Rms.
 */
inline std::vector<double> smoothSitarRms(const std::vector<double>& raw,
                                         double frameMs,
                                         double attackMs,
                                         double releaseMs) {
    if (frameMs <= 0 || attackMs < 0 || releaseMs < 0)
        throw std::invalid_argument("Invalid DDSP smoothing times");
    if (raw.empty()) return {};
    std::vector<double> result(raw.size());
    double state = std::max(0.0, raw.front());
    for (std::size_t i=0; i<raw.size(); ++i) {
        const double value=std::max(0.0,raw[i]);
        const double ms=(value>state ? attackMs : releaseMs);
        const double decay=ms<=0 ? 0.0 : std::exp(-frameMs/ms);
        state=decay*state+(1.0-decay)*value;
        result[i]=state;
    }
    return result;
}

/**
 * @brief Handle sitar Activity.
 * @param raw Raw.
 * @param belowPeakDb Below Peak Db.
 * @param holdMs Hold Ms.
 * @param frameMs Frame Ms.
 * @return Result of sitar Activity.
 */
inline std::vector<std::uint8_t> sitarActivity(const std::vector<double>& raw,
                                             double belowPeakDb, double holdMs,
                                             double frameMs) {
    if (holdMs<0 || frameMs<=0 || !std::isfinite(belowPeakDb))
        throw std::invalid_argument("Invalid DDSP activity parameters");
    std::vector<std::uint8_t> activity(raw.size(),0);
    if(raw.empty()) return activity;
    const double peak=*std::max_element(raw.begin(),raw.end());
    if(peak<=1e-8) return activity;
    const double threshold=std::max(1e-8,peak*std::pow(10.0,belowPeakDb/20.0));
    const double lowerThreshold=0.5*threshold;
    const auto holdFrames=static_cast<std::size_t>(std::ceil(holdMs/frameMs));
    bool active=false;
    std::size_t lowFrames=0;
    for(std::size_t i=0;i<raw.size();++i) {
        if(!active) {
            if(raw[i]>=threshold) {active=true;lowFrames=0;}
        } else if(raw[i]>=lowerThreshold) {
            lowFrames=0;
        } else if(++lowFrames>holdFrames) {
            active=false;
            lowFrames=0;
        }
        activity[i]=active ? 1 : 0;
    }
    return activity;
}





/**
 * @brief Handle smooth Noise Block Join.
 * @param block Block.
 * @param correctionSamples Correction Samples.
 * @param newNote New Note.
 * @param havePrevious Have Previous.
 * @param previousTail Previous Tail.
 */
inline void smoothNoiseBlockJoin(std::vector<float>& block,
                                 std::size_t correctionSamples,
                                 bool newNote,
                                 bool& havePrevious,
                                 float& previousTail) {
    if (newNote) havePrevious = false;
    if (block.empty()) return;
    if (havePrevious && correctionSamples > 0) {
        const std::size_t length = std::min(block.size(), correctionSamples);
        const double jump = static_cast<double>(block.front()) - previousTail;
        for (std::size_t n=0; n<length; ++n) {

            const double position = (length == 1) ? 0.0 :
                                    static_cast<double>(n) / static_cast<double>(length - 1);
            const double taper = 0.5 * (1.0 + std::cos(3.14159265358979323846 * position));
            block[n] = static_cast<float>(static_cast<double>(block[n]) - jump * taper);
        }
    }
    previousTail = block.back();
    havePrevious = true;
}

/**
 * @brief Handle stable Sitar Stereo Gains.
 * @param leftEnergy Left Energy.
 * @param rightEnergy Right Energy.
 * @return Result of stable Sitar Stereo Gains.
 */
inline std::array<double,2> stableSitarStereoGains(double leftEnergy,
                                                  double rightEnergy) {
    const double l=std::sqrt(std::max(0.0,leftEnergy));
    const double r=std::sqrt(std::max(0.0,rightEnergy));
    if(l+r < 1e-12) return {1.0,1.0};


    const double left=std::clamp(2.0*l/(l+r),0.35,1.65);
    return {left,2.0-left};
}
}
