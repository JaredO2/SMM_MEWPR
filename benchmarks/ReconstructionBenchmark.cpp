#include "polyphony/PolyphonicAnalyzer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>

using namespace polyphony;
namespace {
using Clock=std::chrono::steady_clock;
/**
 * @brief Handle elapsed.
 * @param a First input.
 * @param b Second input.
 * @return Result of elapsed.
 */
double elapsed(Clock::time_point a,Clock::time_point b) {return std::chrono::duration<double>(b-a).count();}
}
/**
 * @brief Execute the command-line entry point.
 * @param argc Argc.
 * @param argv Command-line arguments.
 * @return Result of main.
 */
int main(int argc,char** argv) {
    try {
        int seconds=12,stems=24,threads=12;
        for(int i=1;i<argc;i++) {
            if(i+1>=argc) throw std::runtime_error("Missing benchmark option value");
            const std::string option=argv[i++];
            const int v=std::stoi(argv[i]);
            if(option=="--seconds") seconds=v;
            else if(option=="--stems") stems=v;
            else if(option=="--threads") threads=v;
            else throw std::runtime_error("Unknown benchmark option: "+option);
        }
        if(seconds<1||seconds>120||stems<0||stems>48||threads<1||threads>64)
            throw std::runtime_error("Expected --seconds 1..120 --stems 0..48 --threads 1..64");
        Config cfg;
        const int rate=44100;
        const size_t frames=static_cast<size_t>(rate)*static_cast<size_t>(seconds);
        Audio input{rate,1,std::vector<float>(frames)};
        const size_t analysisFrames=frames/cfg.hopSize+1;
        Analysis a;
        a.config=cfg;
        a.frameRate=static_cast<double>(rate)/cfg.hopSize;
        a.frameRms.assign(analysisFrames,0.1);
        for(int j=0;j<stems;j++) {
            const int pitch=48+j;
            Track t;
            t.pitchIndex=pitch;
            t.frequencyHz=hzForPitch(pitch);
            t.totalActivation=0;
            t.activation.assign(analysisFrames,0.0);
            const int group=j/3;
            const int groups=(stems+2)/3;
            for(size_t f=0;f<analysisFrames;f++) {
                const int activeGroup=std::min(groups-1,static_cast<int>((f*cfg.hopSize*groups)/frames));
                if(group==activeGroup) {t.activation[f]=1.0-(j%3)*0.15; t.totalActivation+=t.activation[f];}
            }
            a.tracks.push_back(std::move(t));
        }
        for(size_t s=0;s<frames;s++) {
            const double time=static_cast<double>(s)/rate;
            const int groups=(stems+2)/3;
            const int group=stems==0 ? 0 : std::min(groups-1,static_cast<int>(time*groups/seconds));
            double v=0;
            for(int i=group*3;i<std::min(stems,group*3+3);i++)
                v+=0.07*std::sin(2*std::numbers::pi*hzForPitch(48+i)*time);
            input.samples[s]=static_cast<float>(v);
        }
        std::cout<<seconds<<" sec @ 44.1 kHz mono; "<<stems<<" pitch tracks; "<<threads<<" workers\n"<<std::flush;
        const auto beginSerial=Clock::now();
        auto serial=reconstruct(input,a,1);
        const auto endSerial=Clock::now();
        const auto beginParallel=Clock::now();
        auto parallel=reconstruct(input,a,static_cast<unsigned>(threads));
        const auto endParallel=Clock::now();
        const double st=elapsed(beginSerial,endSerial), mt=elapsed(beginParallel,endParallel);
        if(serial.mixture.samples!=parallel.mixture.samples || serial.residual.samples!=parallel.residual.samples)
            throw std::runtime_error("Serial/parallel mixture or residual mismatch");
        for(size_t i=0;i<serial.stems.size();i++)
            if(serial.stems[i].samples!=parallel.stems[i].samples)
                throw std::runtime_error("Serial/parallel stem mismatch");
        std::cout<<std::fixed<<std::setprecision(3)
                 <<"Serial reconstruction:   "<<st<<" s\n"
                 <<"Parallel reconstruction: "<<mt<<" s\n"
                 <<"Speedup: "<<st/std::max(mt,1e-9)<<"x\n"
                 <<"SNR: "<<parallel.snrDb<<" dB\n"
                 <<"Bit-identical stems, residual, and mixture: PASS\n";
        return 0;
    } catch(const std::exception& ex) {
        std::cerr<<"Benchmark ERROR: "<<ex.what()<<'\n'; return 1;
    }
}
