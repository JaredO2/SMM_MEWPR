/**
 * @brief Check Fail.
 * @param fn Fn.
 */
#include "polyphony/PerformanceExport.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
using namespace polyphony::m320bridge;
namespace fs=std::filesystem;
void checkFail(auto fn){bool failed=false;try{fn();}catch(const std::exception&){failed=true;}if(!failed)throw std::runtime_error("expected failure");}
/**
 * @brief Execute the command-line entry point.
 * @param argc Argc.
 * @param argv Command-line arguments.
 * @return Result of main.
 */
int main(int argc,char** argv){
    if(argc!=2){std::cerr<<"expected test folder";return 2;}
    const fs::path dir=argv[1];fs::create_directories(dir);
    fs::remove(dir/"performance.json");
    assert(sha256("")=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(sha256("abc")=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert(sha256(std::string(1000000,'a'))=="cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    assert(midiFromStem("voice_C4.wav")==60);
    assert(midiFromStem("voice_Fs2.wav")==42);
    assert(midiFromStem("voice_Gs-1.wav")==8);
    checkFail([]{midiFromStem("voice_H4.wav");});
    const auto input=dir/"plan.csv",audio=dir/"audio.wav",out=dir/"performance.json";
    {
        std::ofstream f(input,std::ios::binary);
        f<<"stem,start_frame,end_frame,target_rms_db\r\nvoice_C4.wav,0,50,-24.5\r\nvoice_Fs2.wav,12,120,-32.125\r\nvoice_C4.wav,50,101,-30.75\r\n";
    }
    {std::ofstream f(audio,std::ios::binary);f<<"wav test bytes";}
    const auto x=importPlan(input,audio,"test performance",48000,96000);
    assert(x.performance.events.size()==3);
    assert(x.performance.events[1].start_sample==11520);
    assert(x.performance.events[1].end_sample==115200);
    assert(x.truncated_tails==2);
    assert(x.plan_sha256==sha256File(input));
    const auto serialized=json(x);
    assert(serialized.find("\"schema\": \"music.performance/1\"")!=std::string::npos);
    writeNewFile(out,serialized);
    assert(readBytes(out)==serialized);
    checkFail([&]{writeNewFile(out,serialized);});

    {std::ofstream f(input,std::ios::binary|std::ios::trunc);f<<"stem,start_frame,end_frame,target_rms_db\nvoice_C4.wav,100,120,-20\n";}
    checkFail([&]{importPlan(input,audio,"bad",48000,96000);});
    {std::ofstream f(input,std::ios::binary|std::ios::trunc);f<<"stem,start_frame,end_frame,target_rms_db\nvoice_C4.wav,0,1,nan\n";}
    checkFail([&]{importPlan(input,audio,"bad",48000,96000);});
    const auto ctrl=dir/"controls.csv";
    {
        std::ofstream f(ctrl,std::ios::binary);
        f<<"event_id,parameter,offset_samples,value,unit\n"
            "e000000,amplitude_gain_db,0,-1.5,dB\n"
            "e000000,amplitude_gain_db,480,0,dB\n"
            "e000001,pitch_deviation_cents,0,10,cents\n";
    }
    const auto c=importControls(ctrl,x);
    assert(c.points.size()==3);
    assert(controlsJson(c,x,sha256(serialized)).find("music.performance.controls/1")!=std::string::npos);
    {std::ofstream f(ctrl,std::ios::binary|std::ios::trunc);f<<"event_id,parameter,offset_samples,value,unit\ne000000,amplitude_gain_db,50000,-1,dB\n";}
    checkFail([&]{importControls(ctrl,x);});
    checkFail([&]{importPlan(input,audio,"bad",44100,96000,0.001);});
    std::cout<<"M320B C++ bridge contract passed\n";
}
