#include "polyphony/PerceptualTimbre.h"
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>
using namespace polyphony;
/**
 * @brief Handle expect.
 * @param ok Ok.
 * @param message Message.
 */
static void expect(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
/**
 * @brief Compute root-mean-square amplitude.
 * @param a First input.
 * @return Result of rms.
 */
static double rms(const Audio& a) {
    double v=0;
    for(auto x:a.samples)v+=x*x;
    return std::sqrt(v/std::max<std::size_t>(1,a.samples.size()));
}
/**
 * @brief Handle frequency Magnitude.
 * @param a First input.
 * @param hz Hz.
 * @return Result of frequency Magnitude.
 */
static double frequencyMagnitude(const Audio& a,double hz) {

    const auto n=a.frames();
    double re=0,im=0;
    for(std::size_t j=0;j<n;j++) {
        const double ph=2*std::numbers::pi*hz*j/a.sampleRate;
        re+=a.samples[j*a.channels]*std::cos(ph);
        im+=a.samples[j*a.channels]*std::sin(ph);
    }
    return std::hypot(re,im)/n;
}
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main() {
 try {
    constexpr int sr=16000;
    Audio dry{sr,2,{}},wet{sr,2,{}};
    dry.samples.resize(sr*2);wet.samples.resize(sr*2);
    for(int i=0;i<sr;i++) {
        const double t=static_cast<double>(i)/sr;
        const double source=0.15*std::sin(2*std::numbers::pi*200*t)
                           +0.01*std::sin(2*std::numbers::pi*3200*t);
        const double synth=0.065*std::sin(2*std::numbers::pi*200*t)
                           +0.09*std::sin(2*std::numbers::pi*3200*t);
        dry.samples[2*i]=static_cast<float>(source);
        dry.samples[2*i+1]=static_cast<float>(source*0.85);
        wet.samples[2*i]=static_cast<float>(synth);
        wet.samples[2*i+1]=static_cast<float>(synth*0.85);
    }
    Audio reference200{sr,1,std::vector<float>(sr)},reference3200=reference200;
    for(int i=0;i<sr;i++) {
        reference200.samples[i]=static_cast<float>(0.1*std::sin(2*std::numbers::pi*200*i/sr));
        reference3200.samples[i]=static_cast<float>(0.1*std::sin(2*std::numbers::pi*3200*i/sr));
    }
    const double lowLevel=approximateKWeightedDb(reference200,1000,sr-1000);
    const double highLevel=approximateKWeightedDb(reference3200,1000,sr-1000);
    const double unweighted=20*std::log10(0.1/std::sqrt(2.0));
    expect(std::abs(lowLevel-unweighted)<1.5,"K weighting must not attenuate 200Hz excessively");
    expect(highLevel>lowLevel+2.0 && highLevel<lowLevel+6.0,
           "K weighting must emphasize upper-mid frequencies in expected range");
    PerceptualSettings opt;
    auto off=processPerceptualTimbre(dry,wet,{{0,"activity"}},20,200,opt);
    expect(off.audio.samples==wet.samples,"Off must be exactly unchanged");
    expect(off.events.empty(),"Off must not generate gain events");
    opt.mode=PerceptualMode::Loudness;
    auto loud=processPerceptualTimbre(dry,wet,{{0,"activity"}},20,200,opt);
    expect(loud.events.size()==1,"Expected one loudness event");
    expect(loud.events[0].eligible,"Normal event should be eligible");
    expect(loud.events[0].appliedGainDb<=opt.maximumBoostDb+1e-7,
           "Gain must not exceed cap");
    expect(loud.events[0].appliedGainDb>=-opt.maximumCutDb-1e-7,
           "Cut must not exceed cap");
    const auto ratio0=frequencyMagnitude(wet,200)/frequencyMagnitude(wet,3200);
    const auto ratioL=frequencyMagnitude(loud.audio,200)/frequencyMagnitude(loud.audio,3200);
    expect(std::abs(20*std::log10(ratio0/ratioL))<0.06,
           "Loudness mode must not alter spectral balance");
    opt.mode=PerceptualMode::Hybrid;
    auto hybrid=processPerceptualTimbre(dry,wet,{{0,"activity"}},20,200,opt);
    const auto ratioH=frequencyMagnitude(hybrid.audio,200)/frequencyMagnitude(hybrid.audio,3200);
    expect(ratioH>ratioL*1.05,"Hybrid mode should restore some low-harmonic balance");
    opt.mode=PerceptualMode::Enhanced;
    auto enhanced=processPerceptualTimbre(dry,wet,{{0,"activity"}},20,200,opt);
    const auto ratioE=frequencyMagnitude(enhanced.audio,200)/frequencyMagnitude(enhanced.audio,3200);
    expect(ratioE>ratioH*1.03,"Enhanced mode should further favor fundamental over presence band");
    expect(std::isfinite(rms(enhanced.audio)) && rms(enhanced.audio)>0,
           "Output must be nonzero and finite");

    Audio quiet=dry;
    for(auto& x:quiet.samples)x*=1e-5f;
    opt.mode=PerceptualMode::Loudness;
    auto q=processPerceptualTimbre(quiet,wet,{{0,"activity"}},20,200,opt);
    expect(!q.events[0].eligible && q.events[0].appliedGainDb==0,
           "Silent dry tracks must not be boosted");

    opt.mode=PerceptualMode::Enhanced;
    auto repeated=processPerceptualTimbre(dry,wet,{{0,"activity"},{15,"audio"},{30,"audio"}},20,200,opt);
    expect(repeated.events.size()==3,"Repeated events should remain independently calibrated");
    expect(repeated.audio.frames()==wet.frames() && repeated.audio.channels==wet.channels,
           "Event processing must preserve sample count/channel count");
    auto wrong=wet;wrong.sampleRate++;
    try{processPerceptualTimbre(dry,wrong,{},20,200,opt);throw std::runtime_error("Mismatched rate accepted");}
    catch(const std::invalid_argument&){}
    std::cout<<"Perceptual timbre tests passed. RMS dry "<<rms(dry)
             <<" wet "<<rms(wet)<<" hybrid "<<rms(hybrid.audio)<<"\n";
    return 0;
 }catch(const std::exception& e){std::cerr<<"Perceptual timbre failure: "<<e.what()<<'\n';return 1;}
}
