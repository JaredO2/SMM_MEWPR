#include "polyphony/BasicPitch.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

using namespace polyphony;
/**
 * @brief Require.
 * @param condition Condition.
 * @param message Message.
 */
void require(bool condition,const char* message) {
    if(!condition) throw std::runtime_error(message);
}
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main() {
    BasicPitchActivations windowed;
    windowed.frames=160;
    windowed.retainedFramesPerWindow=142;
    windowed.sourceDurationSeconds=1.80;
    windowed.notes.assign(windowed.frames*kBasicPitchBins,0.01f);
    windowed.onsets=windowed.notes;
    for(size_t t=130;t<160;t++) windowed.notes[t*kBasicPitchBins+39]=0.9f;
    windowed.onsets[130*kBasicPitchBins+39]=0.95f;
    require(std::abs(windowed.frameSeconds(142)-36164.0/22050)<1e-12,"Window boundary clock mismatch");
    require(std::abs(windowed.frameAtSeconds(windowed.frameSeconds(142))-142)<1e-9,"Window inverse clock mismatch");
    const auto boundaryEvents=decodeBasicPitch(windowed);
    require(boundaryEvents.size()==1,"Window-spanning note missing");
    require(std::abs(boundaryEvents[0].endSeconds-1.80)<1e-12,"Source boundary clipping mismatch");
    BasicPitchActivations a;
    a.frames=120;
    a.notes.assign(a.frames*kBasicPitchBins,0.01f);
    a.onsets.assign(a.frames*kBasicPitchBins,0.01f);
    a.contours.assign(a.frames*kBasicPitchContourBins,0.0f);
    auto add=[&](int pitch,size_t first,size_t last) {
        auto bin=static_cast<size_t>(pitch-21);
        for(size_t i=first;i<last;i++) a.notes[i*kBasicPitchBins+bin]=0.90f;
        a.onsets[first*kBasicPitchBins+bin]=0.95f;
    };

    add(60,10,90);
    add(64,10,70);
    add(67,25,80);
    a.onsets[50*kBasicPitchBins+(60-21)]=0.99f;
    add(72,95,97);
    const auto events=decodeBasicPitch(a);
    require(events.size()==4,"Expected four note events from three simultaneous pitches with one reattack");
    int count60=0;
    for(const auto& event:events) if(event.midiPitch==60) count60++;
    require(count60==2,"Repeated note must be split into two events");
    require(std::any_of(events.begin(),events.end(),[](const auto& x){return x.midiPitch==64;}),"E4 missing");
    require(std::any_of(events.begin(),events.end(),[](const auto& x){return x.midiPitch==67;}),"G4 missing");
    require(std::none_of(events.begin(),events.end(),[](const auto& x){return x.midiPitch==72;}),"Short ghost should be rejected");

    Audio audio;
    audio.sampleRate=44100;
    audio.channels=1;
    audio.samples.resize(static_cast<size_t>(audio.sampleRate)*2);
    for(size_t i=0;i<audio.frames();i++){
        const double t=static_cast<double>(i)/audio.sampleRate;
        audio.samples[i]=static_cast<float>(0.2*std::sin(2*std::numbers::pi*hzForPitch(60)*t)
           +0.16*std::sin(2*std::numbers::pi*hzForPitch(64)*t)
           +0.13*std::sin(2*std::numbers::pi*hzForPitch(67)*t));
    }
    Config cfg;
    cfg.firstPitch=48;
    cfg.lastPitch=88;
    const auto analysis=projectBasicPitch(audio,cfg,a,events);
    require(analysis.tracks.size()==3,"Expected three pitch tracks");
    require(analysis.frameRms.size()==audio.frames()/static_cast<size_t>(cfg.hopSize)+1,"STFT frame count mismatch");
    const auto rebuilt=reconstruct(audio,analysis);
    require(rebuilt.snrDb>100.0,"Low reconstruction SNR");
    require(rebuilt.maxAbsoluteError<0.0001,"High reconstruction max error");


    BasicPitchActivations dropout;
    dropout.frames=260;
    dropout.notes.assign(dropout.frames*kBasicPitchBins,0.01f);
    dropout.onsets.assign(dropout.frames*kBasicPitchBins,0.0f);
    const auto neuralBin=[](int midi){return static_cast<size_t>(midi-21);};
    for(size_t k=9;k<85;k++) dropout.notes[k*kBasicPitchBins+neuralBin(60)]=0.83f;
    for(size_t k=9;k<20;k++) dropout.notes[k*kBasicPitchBins+neuralBin(72)]=0.81f;
    for(size_t k=9;k<44;k++) dropout.notes[k*kBasicPitchBins+neuralBin(67)]=0.78f;
    const std::vector<BasicPitchEvent> dropoutEvents={
        {60,0.10,1.0,0.81f}, {72,0.10,0.23,0.81f}, {67,0.10,0.53,0.78f}
    };
    Audio sustainedAudio;
    sustainedAudio.sampleRate=44100;
    sustainedAudio.channels=1;
    sustainedAudio.samples.resize(44100*2);
    for(size_t k=0;k<sustainedAudio.frames();k++) {
        const double time=static_cast<double>(k)/44100.0;
        const double envelope=time<0.10?0.0:std::exp(-0.50*(time-0.10));
        sustainedAudio.samples[k]=static_cast<float>(envelope*(
            0.14*std::sin(2*std::numbers::pi*hzForPitch(60)*time) +
            0.14*std::sin(2*std::numbers::pi*hzForPitch(72)*time) +
            0.14*std::sin(2*std::numbers::pi*hzForPitch(67)*time)));
    }
    Config legacyConfig;
    legacyConfig.firstPitch=60;
    legacyConfig.lastPitch=72;
    legacyConfig.maxStems=3;
    auto oldAnalysis=projectBasicPitch(sustainedAudio,legacyConfig,dropout,dropoutEvents);
    Config sustainConfig=legacyConfig;
    sustainConfig.sustainNeuralEvents=true;
    sustainConfig.fundamentalBoost=3.0;
    auto newAnalysis=projectBasicPitch(sustainedAudio,sustainConfig,dropout,dropoutEvents);
    auto pitchTrack=[](const Analysis& analysis,int midi)->const Track& {
        for(const auto& track:analysis.tracks) if(track.pitchIndex==midi) return track;
        throw std::runtime_error("Expected pitch track is missing");
    };
    const size_t atOneSecond=static_cast<size_t>(1.05*newAnalysis.frameRate);
    require(pitchTrack(oldAnalysis,72).activation[atOneSecond]==0.0,
            "Legacy C5 activation should be off after premature event termination");
    require(pitchTrack(newAnalysis,72).activation[atOneSecond]>0.02,
            "Sustain projection should retain C5 through its acoustic decay");
    require(pitchTrack(newAnalysis,67).activation[atOneSecond]>0.02,
            "Sustain projection should retain G4 despite neural note-off");
    const auto sustainedRecon=reconstruct(sustainedAudio,newAnalysis,4);
    require(sustainedRecon.snrDb>100.0,"Sustain projection broke additive reconstruction");
    auto segmentRms=[&](const Audio& y,double a,double b) {
        double square=0;
        const auto start=static_cast<size_t>(a*y.sampleRate);
        const auto end=static_cast<size_t>(b*y.sampleRate);
        for(size_t k=start;k<end;k++) square+=y.samples[k]*y.samples[k];
        return std::sqrt(square/static_cast<double>(end-start));
    };
    double c5Rms=0,g4Rms=0;
    for(size_t k=0;k<newAnalysis.tracks.size();k++) {
        if(newAnalysis.tracks[k].pitchIndex==72) c5Rms=segmentRms(sustainedRecon.stems[k],1.0,1.25);
        if(newAnalysis.tracks[k].pitchIndex==67) g4Rms=segmentRms(sustainedRecon.stems[k],1.0,1.25);
    }
    require(c5Rms>0.005 && g4Rms>0.005,
            "C5/G4 masked stems must still contain audio after classifier note-off");



    BasicPitchActivations h;
    h.frames=100;h.notes.assign(h.frames*kBasicPitchBins,0.01f);h.onsets=h.notes;
    for(size_t t=5;t<80;t++) h.notes[t*kBasicPitchBins+39]=(t<20?0.8f:0.18f);
    h.onsets[5*kBasicPitchBins+39]=0.9f;
    h.onsets[45*kBasicPitchBins+39]=0.9f;
    h.onsets[30*kBasicPitchBins+43]=0.99f;
    BasicPitchConfig hc;hc.hysteresis=true;hc.minDurationMs=40.;
    const auto he=decodeBasicPitch(h,hc);
    require(he.size()==2,"Hysteresis should preserve sustained note and repeat, reject unsupported spike");
    require(he[0].midiPitch==60&&he[1].midiPitch==60,"Unexpected hysteretic pitch");
    require(std::abs(he[0].endSeconds-45*h.hopSeconds())<1e-9,"Unexpected first repeat boundary");
    require(std::abs(he[1].endSeconds-80*h.hopSeconds())<1e-9,"Weak continuation truncated");
    hc.continuationThreshold=0.8f;
    bool badH=false;try{decodeBasicPitch(h,hc);}catch(const std::runtime_error&){badH=true;}
    require(badH,"Invalid hysteresis configuration accepted");
    bool rejected=false;
    try { BasicPitchActivations invalid; decodeBasicPitch(invalid); }
    catch(const std::runtime_error&) {rejected=true;}
    require(rejected,"Invalid activation tensors should be rejected");
    std::cout<<"BasicPitch decoder and reconstruction test passed: "<<rebuilt.snrDb<<" dB SNR\n";
}
