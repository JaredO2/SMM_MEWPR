#include "polyphony/SitarNoteEvents.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace polyphony;
/**
 * @brief Check.
 * @param value Value to process.
 * @param message Message.
 */
static void check(bool value,const char* message){if(!value)throw std::runtime_error(message);}
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main(){
 try {

    std::vector<double> rms(80,0.003);
    std::vector<std::uint8_t> active(80,1);
    for(std::size_t i=0;i<80;i++) rms[i]=0.015*std::exp(-0.035*i)+0.0006;
    for(auto onset : {std::size_t(18),std::size_t(44)}) {
        for(std::size_t i=onset;i<80;i++) rms[i]+=0.012*std::exp(-0.11*(i-onset));
    }
    auto off=detectSitarOnsets(rms,active,{},SitarRetriggerMode::Off);
    check(off.size()==1 && off.front().frame==0,"Off must preserve legacy onset behavior");
    auto detected=detectSitarOnsets(rms,active,{},SitarRetriggerMode::Audio);
    check(detected.size()==3,"Audio should detect two repeated plucks");
    check(std::abs(static_cast<int>(detected[1].frame)-18)<=1,"First repeated pluck missed");
    check(std::abs(static_cast<int>(detected[2].frame)-44)<=1,"Second repeated pluck missed");
    auto hybrid=detectSitarOnsets(rms,active,{0.36,0.88},SitarRetriggerMode::Hybrid);
    check(hybrid.size()==3,"Hybrid must not double-count onsets");


    const std::vector<double> flat(60,0.01);
    const std::vector<std::uint8_t> flatActive(60,1);
    const auto noEvent=detectSitarOnsets(flat,flatActive,{},SitarRetriggerMode::Audio);
    const auto fromReference=detectSitarOnsets(flat,flatActive,{0.40},SitarRetriggerMode::Hybrid);
    check(noEvent.size()==1 && fromReference.size()==2 && fromReference[1].frame==20,
          "Hybrid onset must respect the event CSV while audio mode stays unchanged");

    auto silent=rms;
    for(auto& v:silent) v*=1e-5;
    auto quiet=detectSitarOnsets(silent,active,{},SitarRetriggerMode::Audio);
    check(quiet.size()==1,"Silent features must not create extra attacks");


    constexpr int sr=16000;
    std::vector<float> dry(sr,0.0f), wet(sr,0.0f), output;
    for(int i=0;i<sr;i++) {
        const double wave=std::sin(i*2.0*3.141592653589793*220.0/sr);
        dry[i]=static_cast<float>(0.10*wave);
        wet[i]=static_cast<float>((i<sr/2 ? 0.05:0.10)*wave);
    }
    auto report=matchSitarEventLevels(dry,wet,output,1,sr,
        {{0,"activity"},{25,"audio"}},20.0,1.0,6.0,30.0);
    check(report.size()==2,"Expected two gain events");
    check(report[0].appliedDb>5.8 && report[0].appliedDb<6.01,"First event gain mismatch");
    check(std::abs(report[1].appliedDb)<0.1,"Second event shouldn't be boosted");
    check(std::abs(output[4001]) > std::abs(wet[4001])*1.8,
          "The first note should be noticeably louder after calibration");
    check(std::abs(output[12000]-wet[12000])<0.001,"Second note must converge to unity");
    auto untouched=matchSitarEventLevels(dry,wet,output,1,sr,{{0,"activity"}},20,0,6);
    check(untouched.empty() && output==wet,"Disabled matcher must be bit-identical");
    std::cout<<"Sitar note events tests passed.\n";
 }catch(const std::exception& e){std::cerr<<"Sitar note events failure: "<<e.what()<<'\n';return 1;}
}
