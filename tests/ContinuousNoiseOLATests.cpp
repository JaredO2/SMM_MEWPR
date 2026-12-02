#include "polyphony/ContinuousNoiseOLA.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using polyphony::ContinuousNoiseOLA;
/**
 * @brief Handle expect.
 * @param ok Ok.
 * @param what What.
 */
void expect(bool ok, const char* what) {if(!ok) throw std::runtime_error(what);}
/**
 * @brief Execute the command-line entry point.
 * @return Result of main.
 */
int main() {
    try {
        std::vector<float> flat(65,0.35f);


        const std::vector<std::vector<float>> coarse(10,flat),fine(20,flat);
        auto a=ContinuousNoiseOLA(320).render(coarse,0);
        auto b=ContinuousNoiseOLA(160).render(fine,0);
        expect(a.size()==3200 && b.size()==a.size(),"Output sample count");
        double maxDiff=0.0, energy=0.0;
        for(std::size_t n=0;n<a.size();n++) {
            maxDiff=std::max(maxDiff,std::abs(static_cast<double>(a[n])-b[n]));
            energy+=static_cast<double>(a[n])*a[n];
            expect(std::isfinite(a[n]),"Nonfinite noise sample");
        }
        expect(maxDiff<1e-6,"Continuous stationary filter depends on block length");
        expect(energy/a.size()>1e-6,"Noise unexpectedly silent");
        expect(a==ContinuousNoiseOLA(320).render(coarse,0),"Noise not deterministic");
        const auto differentSeed=ContinuousNoiseOLA(320,16000,143u).render(coarse,0);
        expect(differentSeed!=a,"Independent voices must use decorrelated noise seeds");
        const std::vector<std::vector<float>> silent(8);
        const auto silence=ContinuousNoiseOLA(320).render(silent);
        expect(std::all_of(silence.begin(),silence.end(),[](float v){return v==0;}),
               "Silent noise controls must yield silence");
        std::vector<std::vector<float>> gated(8);
        gated[1]=flat;gated[2]=flat;gated[3]=flat;
        const auto gate=ContinuousNoiseOLA(320).render(gated,0);
        double tail=0.0,late=0.0;
        for(std::size_t n=4*320;n<4*320+120;n++) tail+=gate[n]*gate[n];
        for(std::size_t n=6*320;n<gate.size();n++) late+=gate[n]*gate[n];
        expect(tail>1e-10,"Note-off noise transition has no crossfade tail");
        expect(late==0.0,"Noise incorrectly persists long after note-off");
        auto changed=gated;
        std::fill(changed[2].begin(),changed[2].end(),0.02f);
        const auto smooth=ContinuousNoiseOLA(320).render(changed,40);
        const auto raw=ContinuousNoiseOLA(320).render(changed,0);
        double change=0;
        for(std::size_t n=2*320;n<4*320;n++) change+=std::abs(smooth[n]-raw[n]);
        expect(change>1e-3,"Control smoothing has no effect on changed bands");
        bool bad=false;
        try{ContinuousNoiseOLA(320).render({std::vector<float>(4,1.0f)});}catch(const std::invalid_argument&){bad=true;}
        expect(bad,"Invalid control length not rejected");
        std::cout<<"Continuous filtered-noise OLA tests passed. Max stationary diff="<<maxDiff<<"\n";
    }catch(const std::exception& ex){
        std::cerr<<"Noise OLA test failure: "<<ex.what()<<"\n";
        return 1;
    }
    return 0;
}
