#include "polyphony/BasicPitch.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace polyphony {
namespace {
/**
 * @brief Validate Matrix.
 * @param a First input.
 */
void validateMatrix(const BasicPitchActivations& a) {
    if(a.frames==0 || a.notes.size()!=a.frames*kBasicPitchBins ||
       a.onsets.size()!=a.frames*kBasicPitchBins ||
       (!a.contours.empty()&&a.contours.size()!=a.frames*kBasicPitchContourBins))
        throw std::runtime_error("Invalid Basic Pitch activation shapes: expected [T,88] notes/onsets, [T,264] contours");
}
/**
 * @brief Validate Config.
 * @param c C.
 */
void validateConfig(const BasicPitchConfig& c) {
    if(c.frameThreshold<=0||c.frameThreshold>=1||c.onsetThreshold<=0||c.onsetThreshold>=1||
       c.minDurationMs<0||c.gapToleranceFrames<0||c.gapToleranceFrames>30||
       c.minPitch<21||c.maxPitch>108||c.minPitch>c.maxPitch)
        throw std::runtime_error("Invalid Basic Pitch decoder configuration");
}
}

/**
 * @brief Decode Basic Pitch.
 * @param a First input.
 * @param cfg Cfg.
 * @return Result of decode Basic Pitch.
 */
std::vector<BasicPitchEvent> decodeBasicPitch(const BasicPitchActivations& a,const BasicPitchConfig& cfg) {
    validateMatrix(a); validateConfig(cfg);
    if(cfg.hysteresis && (!(cfg.continuationThreshold>0 && cfg.continuationThreshold<=cfg.frameThreshold) ||
        cfg.reattackSpacingFrames<3 || cfg.reattackSpacingFrames>30))
        throw std::runtime_error("Invalid hysteresis thresholds or spacing");
    std::vector<BasicPitchEvent> events;
    const int minFrames=std::max(1,static_cast<int>(std::ceil(cfg.minDurationMs/1000.0/a.hopSeconds())));
    for(int pitch=cfg.minPitch;pitch<=cfg.maxPitch;pitch++) {
        const size_t bin=static_cast<size_t>(pitch-kBasicPitchMidiOffset);
        const auto note=[&](size_t i){ return std::clamp(a.notes[i*kBasicPitchBins+bin],0.0f,1.0f); };
        const auto onset=[&](size_t i){ return std::clamp(a.onsets[i*kBasicPitchBins+bin],0.0f,1.0f); };
        bool active=false;
        size_t start=0, lastActive=0;
        int lowFrames=0;
        auto emit=[&](size_t finish) {
            finish=std::min(finish,a.frames);
            if(finish<=start||static_cast<int>(finish-start)<minFrames) return;
            double confidence=0;
            for(size_t t=start;t<finish;t++) confidence+=note(t);
            confidence/=static_cast<double>(finish-start);
            const double onset=a.frameSeconds(start);
            const double offset=a.sourceDurationSeconds>0?std::min(a.frameSeconds(finish),a.sourceDurationSeconds):a.frameSeconds(finish);
            if(offset<=onset) return;
            events.push_back({pitch,onset,offset,static_cast<float>(confidence)});
        };
        for(size_t t=0;t<a.frames;t++) {
            const bool above=note(t)>=cfg.frameThreshold;
            const bool onsetPeak=onset(t)>=cfg.onsetThreshold &&
                (t==0||onset(t)>=onset(t-1)) &&
                (t+1==a.frames||onset(t)>onset(t+1));
            if(cfg.hysteresis) {
                const bool hold=note(t)>=cfg.continuationThreshold;
                const bool attack=onsetPeak && hold;
                if(!active) {
                    if(above || attack) {active=true;start=t;lastActive=t;lowFrames=0;}
                    continue;
                }
                if(attack && t-start>=static_cast<size_t>(std::max(minFrames,cfg.reattackSpacingFrames))) {
                    emit(std::min(t,lastActive+1));
                    start=t;lastActive=t;lowFrames=0;
                }
                if(hold) {lastActive=t;lowFrames=0;}
                else if(++lowFrames>cfg.gapToleranceFrames) {
                    emit(lastActive+1);active=false;lowFrames=0;
                }
                continue;
            }
            if(!active) {
                if(above||onsetPeak) {
                    active=true;
                    start=t;
                    lastActive=t;
                    lowFrames=0;
                }
                continue;
            }
            if(onsetPeak && t>start+2 && above) {
                emit(t);
                start=t;
                lowFrames=0;
            }
            if(above) { lastActive=t; lowFrames=0; }
            else if(++lowFrames>cfg.gapToleranceFrames) {
                emit(lastActive+1);
                active=false;
                lowFrames=0;
            }
        }
        if(active) emit(lastActive+1);
    }
    std::sort(events.begin(),events.end(),[](const auto& a,const auto& b){
        if(a.startSeconds!=b.startSeconds) return a.startSeconds<b.startSeconds;
        return a.midiPitch<b.midiPitch;
    });
    return events;
}

/**
 * @brief Handle project Basic Pitch.
 * @param input Input.
 * @param cfg Cfg.
 * @param a First input.
 * @param events Note event sequence.
 * @return Result of project Basic Pitch.
 */
Analysis projectBasicPitch(const Audio& input, const Config& cfg,
                           const BasicPitchActivations& a,
                           const std::vector<BasicPitchEvent>& events) {
    validateMatrix(a);
    if(input.sampleRate<8000||input.channels<1||input.channels>2||input.samples.empty()||
       cfg.hopSize<1||cfg.fftSize<512||cfg.maxStems<1||cfg.maxStems>64)
        throw std::runtime_error("Invalid audio or spectral reconstruction configuration");
    const size_t nFrames=input.frames()/static_cast<size_t>(cfg.hopSize)+1;
    Analysis result;
    result.config=cfg;
    result.frameRate=static_cast<double>(input.sampleRate)/cfg.hopSize;
    result.frameRms.resize(nFrames,0.0);
    if(cfg.neuralTailMs<0 || cfg.neuralTailMs>10000 || cfg.neuralReleaseMs<=0 || cfg.neuralHoldFloor<0 || cfg.neuralHoldFloor>1)
        throw std::runtime_error("Invalid neural event sustain settings");
    std::vector<Track> all;
    for(int pitch=std::max(21,cfg.firstPitch);pitch<=std::min(108,cfg.lastPitch);pitch++) {
        Track track;
        track.pitchIndex=pitch;
        track.frequencyHz=hzForPitch(pitch);
        track.activation.assign(nFrames,0.0);
        const size_t bin=static_cast<size_t>(pitch-21);

        std::vector<double> prediction(nFrames,0.0);
        for(size_t t=0;t<nFrames;t++) {
            const double time=static_cast<double>(t)/result.frameRate;
            const double modelIndex=a.frameAtSeconds(time);
            const size_t left=static_cast<size_t>(std::clamp(std::floor(modelIndex),0.0,static_cast<double>(a.frames-1)));
            const size_t right=std::min(left+1,a.frames-1);
            const double fraction=std::clamp(modelIndex-static_cast<double>(left),0.0,1.0);
            prediction[t]=std::max(0.0,(1.0-fraction)*a.notes[left*kBasicPitchBins+bin]
                                               +fraction*a.notes[right*kBasicPitchBins+bin]);
        }


        for(const auto& event:events) {
            if(event.midiPitch!=pitch) continue;
            const double start=std::max(0.0,event.startSeconds);
            const double end=std::max(start,event.endSeconds);
            const size_t first=std::min(nFrames,static_cast<size_t>(std::ceil(start*result.frameRate)));
            const size_t stop=std::min(nFrames,static_cast<size_t>(std::ceil(end*result.frameRate)));
            if(first>=stop) continue;
            double eventPeak=0.0;
            for(size_t t=first;t<stop;t++) eventPeak=std::max(eventPeak,prediction[t]);
            eventPeak=std::max(eventPeak,static_cast<double>(event.confidence));
            if(!cfg.sustainNeuralEvents) {
                for(size_t t=first;t<stop;t++)
                    track.activation[t]=std::max(track.activation[t],prediction[t]);
                continue;
            }
            const double floor=cfg.neuralHoldFloor*eventPeak;
            const double lead=0.040;
            const double release=cfg.neuralReleaseMs/1000.0;
            const double tail=cfg.neuralTailMs/1000.0;
            const size_t begin=std::min(nFrames,static_cast<size_t>(std::ceil(std::max(0.0,start-lead)*result.frameRate)));
            const size_t finish=std::min(nFrames,static_cast<size_t>(std::ceil((end+tail)*result.frameRate)));
            for(size_t t=begin;t<finish;t++) {
                const double time=static_cast<double>(t)/result.frameRate;
                double weight=0;
                if(time<start) {
                    weight=floor * (1.0-(start-time)/lead);
                } else if(time<end) {
                    weight=std::max(floor,prediction[t]);
                } else {
                    weight=floor*std::exp(-(time-end)/release);
                }
                track.activation[t]=std::max(track.activation[t],std::max(0.0,weight));
            }
        }
        track.totalActivation=std::accumulate(track.activation.begin(),track.activation.end(),0.0);
        if(track.totalActivation>0) all.push_back(std::move(track));
    }
    std::sort(all.begin(),all.end(),[](const Track& x,const Track& y){return x.totalActivation>y.totalActivation;});
    if(all.size()>static_cast<size_t>(cfg.maxStems)) all.resize(static_cast<size_t>(cfg.maxStems));
    result.tracks=std::move(all);
    size_t voicedFrames=0;
    for(size_t t=0;t<nFrames;t++) {

        const size_t center=t*static_cast<size_t>(cfg.hopSize);
        const size_t lo=center>static_cast<size_t>(cfg.fftSize/2)?center-static_cast<size_t>(cfg.fftSize/2):0;
        const size_t hi=std::min(center+static_cast<size_t>(cfg.fftSize/2),input.frames());
        double power=0;
        for(size_t k=lo;k<hi;k++) for(int channel=0;channel<input.channels;channel++) {
            const double v=input.samples[k*input.channels+channel];
            power+=v*v;
        }
        result.frameRms[t]=std::sqrt(power/std::max(size_t{1},(hi-lo)*static_cast<size_t>(input.channels)));
        for(const auto& track:result.tracks) if(track.activation[t]>0) {voicedFrames++;break;}
    }
    result.estimatedActiveSeconds=voicedFrames/result.frameRate;
    return result;
}
}
