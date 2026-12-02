#include "polyphony/SitarDynamics.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace polyphony;
/**
 * @brief Handle expect.
 * @param yes Yes.
 * @param message Message.
 */
void expect(bool yes,const char* message) {if (!yes) throw std::runtime_error(message);}
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main() {
    try {
        const std::vector<double> noisy{0.02,0.02,0.001,0.021,0.01,0.004,0.0,0.0,0.0,0.0};
        const auto smoothed=smoothSitarRms(noisy,20.0,15.0,180.0);
        expect(smoothed.size()==noisy.size(),"Invalid smoother length");
        expect(smoothed[2]>noisy[2]*5.0,"Transient volume dropout wasn't smoothed");
        expect(smoothed[6]>smoothed[8] && smoothed[8]>0.0,"Release isn't gradual");
        const auto raw=smoothSitarRms(noisy,20.0,0,0);
        expect(raw==noisy,"Zero smoothing must preserve original RMS envelope");

        const auto keep=sitarActivity({0.01,0.01,0,0,0,0,0.01},-30,100,20);
        expect(keep.size()==7 && keep[0] && keep[4] && keep[6],"Gate brief dropout behavior");
        const auto close=sitarActivity({0.01,0.01,0,0,0,0,0,0,0,0},-30,40,20);
        expect(close[3] && !close[4],"Gate should close after hold period");
        const auto pan=stableSitarStereoGains(9.0,1.0);
        expect(std::abs(pan[0]+pan[1]-2.0)<1e-12,"Pan must preserve total gain");
        expect(pan[1]>=0.35,"Pan must not mute the other channel");
        const auto mono=stableSitarStereoGains(0,0);
        expect(mono[0]==1 && mono[1]==1,"Silent stem must default to center");


        bool haveTail=false;
        float last=0.0f;
        std::vector<float> a{0.5f,0.4f,0.3f,0.2f,0.1f};
        smoothNoiseBlockJoin(a,4,true,haveTail,last);
        expect(haveTail && std::abs(last-0.1f)<1e-6,"Noise seam state init");
        std::vector<float> b{0.8f,0.7f,0.6f,0.5f,0.4f};
        smoothNoiseBlockJoin(b,4,false,haveTail,last);
        expect(std::abs(b[0]-0.1f)<1e-6,"Noise boundary jump not removed");
        expect(std::abs(b[3]-0.5f)<1e-6,"Noise correction not tapered out");
        expect(std::abs(last-0.4f)<1e-6,"Noise seam state not updated");
        std::vector<float> c{0.9f,0.8f,0.7f};
        smoothNoiseBlockJoin(c,3,true,haveTail,last);
        expect(std::abs(c[0]-0.9f)<1e-6,"Noise should not bridge distinct notes");
        std::vector<float> d{0.6f,0.5f,0.4f};
        smoothNoiseBlockJoin(d,0,false,haveTail,last);
        expect(std::abs(d[0]-0.6f)<1e-6,"Zero seam setting must be unchanged");
        std::cout<<"Sitar dynamics unit tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Sitar dynamics test failure: "<<e.what()<<"\n";
        return 1;
    }
}
