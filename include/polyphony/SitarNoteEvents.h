#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace polyphony {
enum class SitarRetriggerMode { Off, Audio, Hybrid };
struct SitarOnset {
    std::size_t frame = 0;
    std::string source;
};



/**
 * @brief Handle detect Sitar Onsets.
 * @param rms Rms.
 * @param activity Activity.
 * @param referenceOnsetsSeconds Reference Onsets Seconds.
 * @param mode Mode.
 * @param frameMs Frame Ms.
 * @param minSpacingMs Min Spacing Ms.
 * @param minRiseDb Min Rise Db.
 * @param minRelativeToPeakDb Min Relative To Peak Db.
 * @return Result of detect Sitar Onsets.
 */
inline std::vector<SitarOnset> detectSitarOnsets(
    const std::vector<double>& rms, const std::vector<std::uint8_t>& activity,
    const std::vector<double>& referenceOnsetsSeconds, SitarRetriggerMode mode,
    double frameMs = 20.0, double minSpacingMs = 140.0,
    double minRiseDb = 3.5, double minRelativeToPeakDb = -32.0) {
    if (rms.size()!=activity.size() || frameMs<=0 || minSpacingMs<0 ||
        !std::isfinite(minRiseDb) || minRiseDb<0 || !std::isfinite(minRelativeToPeakDb))
        throw std::invalid_argument("Invalid note onset parameters");
    if (rms.empty()) return {};
    const double peak=*std::max_element(rms.begin(),rms.end());
    const double minimum=std::max(1e-6,peak*std::pow(10.0,minRelativeToPeakDb/20.0));
    const std::size_t spacing=std::max<std::size_t>(1,static_cast<std::size_t>(std::ceil(minSpacingMs/frameMs)));
    const double rise=std::pow(10.0,minRiseDb/20.0);
    std::vector<SitarOnset> candidates;
    for(std::size_t i=0;i<rms.size();++i) {
        if(activity[i] && (i==0 || !activity[i-1]))
            candidates.push_back({i,"activity"});
        if(mode==SitarRetriggerMode::Off || i<3 || !activity[i] || rms[i]<minimum)
            continue;
        const double baseline=(rms[i-1]+rms[i-2]+rms[i-3])/3.0;


        if(rms[i] >= std::max(1e-8,baseline)*rise &&
           rms[i]>=rms[i-1]*1.08)
            candidates.push_back({i,"audio"});
    }
    if(mode==SitarRetriggerMode::Hybrid) {
        for(const auto t : referenceOnsetsSeconds) {
            if(!std::isfinite(t) || t<0) continue;
            const auto frame=static_cast<std::size_t>(std::llround(t*1000.0/frameMs));
            if(frame<rms.size() && activity[frame] && rms[frame]>=minimum)
                candidates.push_back({frame,"reference"});
        }
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){
        return a.frame<b.frame;
    });
    std::vector<SitarOnset> output;
    for(const auto& candidate : candidates) {
        if(output.empty() || candidate.frame>=output.back().frame+spacing) {
            output.push_back(candidate);
        } else if (candidate.frame==output.back().frame && candidate.source=="activity") {
            output.back().source="activity";
        }
    }
    return output;
}




struct SitarEventGain {
    SitarOnset onset;
    double endSeconds = 0.0;
    double dryDb = -120.0;
    double renderedDb = -120.0;
    double appliedDb = 0.0;
};

/**
 * @brief Match Sitar Event Levels.
 * @param dry Dry.
 * @param wet Wet.
 * @param output Output destination or result container.
 * @param channels Channels.
 * @param sampleRate Sample rate in Hz.
 * @param onsets Onsets.
 * @param modelFrameMs Model Frame Ms.
 * @param strength Strength.
 * @param maximumGainDb Maximum Gain Db.
 * @param rampMs Ramp Ms.
 * @return Result of match Sitar Event Levels.
 */
inline std::vector<SitarEventGain> matchSitarEventLevels(
    const std::vector<float>& dry, const std::vector<float>& wet,
    std::vector<float>& output, std::size_t channels, double sampleRate,
    const std::vector<SitarOnset>& onsets, double modelFrameMs,
    double strength, double maximumGainDb, double rampMs = 50.0) {
    if (dry.size()!=wet.size() || channels==0 || dry.size()%channels ||
        sampleRate<=0 || modelFrameMs<=0 || strength<0 || strength>1 ||
        maximumGainDb<0 || maximumGainDb>24 || rampMs<0)
        throw std::invalid_argument("Invalid event matching parameters");
    output=wet;
    std::vector<SitarEventGain> reports;
    if(onsets.empty() || strength==0) return reports;
    const std::size_t frames=dry.size()/channels;
    const auto frameForTime=[&](double seconds){
        return std::min(frames,static_cast<std::size_t>(std::max(0.0,seconds)*sampleRate));
    };
    auto rmsInRange=[&](const std::vector<float>& data,std::size_t a,std::size_t b){
        double energy=0;
        for(std::size_t i=a*channels;i<b*channels;i++) {
            const double x=data[i]; energy+=x*x;
        }
        return b>a ? std::sqrt(energy/static_cast<double>((b-a)*channels)) : 0.0;
    };
    const double alpha = rampMs>0 ? 1.0-std::exp(-1000.0/(rampMs*sampleRate)):1.0;
    std::vector<double> gains(onsets.size(),1.0);
    for(std::size_t e=0;e<onsets.size();e++) {
        const double fromSeconds=onsets[e].frame*modelFrameMs/1000.0;
        const double toSeconds=e+1<onsets.size() ? onsets[e+1].frame*modelFrameMs/1000.0 : frames/sampleRate;
        const std::size_t start=frameForTime(fromSeconds), end=frameForTime(toSeconds);


        const std::size_t offset=std::min(end, start+static_cast<std::size_t>(sampleRate*0.02));
        const std::size_t a=(end>offset+4) ? offset : start;
        const double dryRms=rmsInRange(dry,a,end), wetRms=rmsInRange(wet,a,end);
        double db=0;

        if(end>a && dryRms>1e-5 && wetRms>1e-5) {
            db=std::clamp(20*std::log10(dryRms/wetRms)*strength,
                          -maximumGainDb, maximumGainDb);
            gains[e]=std::pow(10.0,db/20.0);
        }
        auto asDb=[](double x){return 20.0*std::log10(std::max(1e-8,x));};
        reports.push_back({onsets[e],toSeconds,asDb(dryRms),asDb(wetRms),db});
    }
    if (frames==0) return reports;
    std::size_t e=0;
    double gain=1.0;
    for(std::size_t frame=0;frame<frames;frame++) {
        while(e+1<onsets.size() && frame>=frameForTime(onsets[e+1].frame*modelFrameMs/1000.0)) ++e;
        const double target=frame>=frameForTime(onsets.front().frame*modelFrameMs/1000.0) ? gains[e] : 1.0;


        gain += alpha*(target-gain);
        for(std::size_t c=0;c<channels;c++) output[frame*channels+c] =
            static_cast<float>(static_cast<double>(wet[frame*channels+c])*gain);
    }
    return reports;
}
}
