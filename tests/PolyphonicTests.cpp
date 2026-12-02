#include "polyphony/PolyphonicAnalyzer.h"
#include "polyphony/Wav.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <complex>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <vector>

using namespace polyphony;
namespace {
/**
 * @brief Handle expect.
 * @param cond Cond.
 * @param message Message.
 */
void expect(bool cond,const char* message) {if(!cond) throw std::runtime_error(message);}
/**
 * @brief Handle chord.
 * @param notes Notes.
 * @param channels Channels.
 * @return Result of chord.
 */
Audio chord(const std::vector<int>& notes,int channels=1) {
    const int rate=24000;
    const size_t frames=static_cast<size_t>(1.2*rate);
    Audio a{static_cast<uint32_t>(rate),static_cast<uint16_t>(channels),std::vector<float>(frames*channels,0)};
    for(size_t s=0;s<frames;s++) {
        const double t=static_cast<double>(s)/rate;
        if(t>0.08&&t<1.09) {
            double sum=0;
            for(int n:notes) {
                const double phase=2*std::numbers::pi*hzForPitch(n)*(t-0.08);
                const double env=std::min(1.0,(t-0.08)/0.015)*std::min(1.0,(1.09-t)/0.04);
                sum+=0.14*env*(std::sin(phase)+0.32*std::sin(phase*2)+0.13*std::sin(phase*3));
            }
            for(int c=0;c<channels;c++) a.samples[s*channels+c]=static_cast<float>(sum*(c==0?1.0:0.72));
        }
    }
    return a;
}
}
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main() {
    try {
        const auto a=chord({60,64,67},2);
        const auto analysis=analyze(a);
        const auto reconstruction=reconstruct(a,analysis,1);
        const auto parallel=reconstruct(a,analysis,4);
        const auto manyWorkers=reconstruct(a,analysis,24);
        expect(reconstruction.mixture.samples==parallel.mixture.samples,
               "Serial and four-worker mixtures must be bitwise identical");
        expect(reconstruction.mixture.samples==manyWorkers.mixture.samples,
               "Serial and many-worker mixtures must be bitwise identical");
        expect(reconstruction.residual.samples==parallel.residual.samples,
               "Serial and parallel residuals differ");
        expect(reconstruction.stems.size()==parallel.stems.size(),"Parallel stem count mismatch");
        for(size_t i=0;i<reconstruction.stems.size();i++)
            expect(reconstruction.stems[i].samples==parallel.stems[i].samples,
                   "Serial and parallel pitch stems must be bitwise identical");
        std::cerr<<"Recognized:";
        for(const auto& t:analysis.tracks) std::cerr<<' '<<t.pitchIndex;
        std::cerr<<"\nSNR "<<reconstruction.snrDb<<" dB error "<<reconstruction.maxAbsoluteError<<'\n';

        expect(reconstruction.snrDb>90.0,"Additive reconstruction must achieve >90 dB SNR");
        expect(reconstruction.maxAbsoluteError<0.00005,"Unexpected reconstruction difference");
        expect(!analysis.tracks.empty(),"No pitches recognized in chord");
        for(const int n:{60,64,67}) {
            bool found=false;
            for(const auto& t:analysis.tracks) if(t.pitchIndex==n) found=true;
            expect(found,"Missing expected note in synthetic C major chord");
        }


        {
            Audio noisy{44100,2,std::vector<float>(static_cast<size_t>(44100)*2,0.0f)};
            for(size_t j=0;j<noisy.frames();j++) {
                const double t=j/44100.0;
                const double env=t<0.02 ? t/0.02 : std::exp(-0.6*(t-0.02));
                const double v=env*(0.13*std::sin(2*std::numbers::pi*hzForPitch(60)*t)+
                                    0.12*std::sin(2*std::numbers::pi*hzForPitch(72)*t)+
                                    0.11*std::sin(2*std::numbers::pi*hzForPitch(67)*t)+
                                    0.10*std::sin(2*std::numbers::pi*hzForPitch(68)*t));
                noisy.samples[j*2]=static_cast<float>(v);
                noisy.samples[j*2+1]=static_cast<float>(v*0.8);
            }
            Config config;
            config.fftSize=8192;
            config.hopSize=512;
            config.fundamentalBoost=3.0;
            const auto nFrames=noisy.frames()/config.hopSize+1;
            Analysis a;
            a.config=config;
            a.frameRate=static_cast<double>(noisy.sampleRate)/config.hopSize;
            a.frameRms.assign(nFrames,0.1);
            for(int pitch:{60,67,72})
                a.tracks.push_back(Track{pitch,hzForPitch(pitch),static_cast<double>(nFrames),
                                         std::vector<double>(nFrames,1.0)});
            const auto classic=reconstruct(noisy,a,1);
            a.config.jointHarmonicSeparation=true;
            const auto joint=reconstruct(noisy,a,1);
            const auto parallelJoint=reconstruct(noisy,a,4);
            expect(joint.snrDb>90 && joint.maxAbsoluteError<0.00005,
                   "Joint masks must preserve additive mixture");
            expect(joint.mixture.samples==parallelJoint.mixture.samples,
                   "Joint separation must be deterministic across workers");
            expect(joint.jointEvidence.size()==nFrames*a.tracks.size(),
                   "Joint diagnostic rows missing");
            const auto component=[&](const Audio& src,double hz)->double {
                std::complex<double> z{0.0,0.0};
                const size_t begin=static_cast<size_t>(0.25*src.sampleRate);
                const size_t end=static_cast<size_t>(0.80*src.sampleRate);
                for(size_t j=begin;j<end;j++) {
                    const double angle=-2*std::numbers::pi*hz*j/src.sampleRate;
                    z+=static_cast<double>(src.samples[j*src.channels])*std::complex<double>(std::cos(angle),std::sin(angle));
                }
                return std::abs(z)/(end-begin);
            };
            const double oldLeak=component(classic.stems[1],hzForPitch(68));
            const double newLeak=component(joint.stems[1],hzForPitch(68));
            expect(newLeak<oldLeak*0.75,
                   "Joint G4 stem should reject neighboring G#4 spectral leakage");
        }
        auto temp=std::filesystem::temp_directory_path()/"polyphony_test_roundtrip.wav";
        saveFloatWav(temp,reconstruction.mixture);
        const auto loaded=loadWav(temp);
        expect(loaded.samples.size()==a.samples.size(),"Bad float WAV round-trip");
        std::filesystem::remove(temp);
        std::cout<<"Polyphonic chord recognition + stereo reconstruction PASS\n";
        return 0;
    } catch(const std::exception& ex) {
        std::cerr<<"TEST FAILURE: "<<ex.what()<<'\n';return 1;
    }
}
