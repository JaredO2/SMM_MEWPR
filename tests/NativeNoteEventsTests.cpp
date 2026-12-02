#include "polyphony/NativeNoteEvents.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace polyphony;
/**
 * @brief Require.
 * @param x Input value or array.
 * @param message Message.
 */
static void require(bool x,const char* message) { if(!x) throw std::runtime_error(message); }
/**
 * @brief Handle rejects.
 * @param f F.
 */
template<class F> static void rejects(F f) { bool yes=false; try{ f(); }catch(const std::exception&){yes=true;} require(yes,"expected rejection"); }
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main() {
    const NativeNoteEvent e{10,60,-24};
    require(nativeExcitationDb(e,0,6)==-24 && nativeExcitationDb(e,49,6)==-24,"body must be constant");
    require(nativeExcitationDb(e,50,6)==-30 && nativeExcitationDb(e,55,6)==-60,"release is independent of body");
    require(nativeTailFrames(0)==0 && nativeTailFrames(41)==3,"tail frame rounding");
    auto g=nativeNoteGain(-20,.05,18);
    require(g.eligible && !g.limited && std::abs(g.appliedDb-6.020599913)<1e-6,"one scalar gain");
    g=nativeNoteGain(-20,.001,18); require(g.limited && g.appliedDb==18,"bounded boost");
    require(!nativeNoteGain(-20,0,18).eligible,"silent render must not be boosted");
    validateNativeNoteFrames({e,{60,80,-30}},80);
    rejects([&]{validateNativeNoteFrames({e,{59,80,-30}},80);});
    rejects([&]{validateNativeNoteFrames({e},59);});
    rejects([&]{nativeTailFrames(-1);});
    auto file=std::filesystem::temp_directory_path()/"polyphonic_native_note_plan_test.csv";
    {std::ofstream f(file); f<<"stem,start_frame,end_frame,target_rms_db\nvoice_A4.wav,10,60,-24\nvoice_A4.wav,60,80,-30\n";}
    auto p=readNativeNotePlan(file); require(p.at("voice_A4.wav").size()==2,"CSV event read");
    {std::ofstream f(file); f<<"stem,start_frame,end_frame,target_rms_db\nvoice_A4.wav,10,60,-24\nvoice_A4.wav,59,80,-30\n";}
    rejects([&]{(void)readNativeNotePlan(file);});
    {std::ofstream f(file); f<<"stem,start_frame,end_frame,target_rms_db\nvoice_A4.wav,10,60,nan\n";}
    rejects([&]{(void)readNativeNotePlan(file);});
    std::filesystem::remove(file);
    std::cout<<"Native note schedule and independent excitation tests passed\n";
}
