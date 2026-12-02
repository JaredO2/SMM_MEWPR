#include "polyphony/PerceptualTimbre.h"
#include "polyphony/Fft.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace polyphony {
namespace {
constexpr double pi=std::numbers::pi_v<double>;
constexpr std::size_t bands=24, fftSize=2048, fftHop=512;
constexpr double eps=1e-16;
struct Biquad {
    double b0=1,b1=0,b2=0,a1=0,a2=0;
    double x1=0,x2=0,y1=0,y2=0;
    /**
     * @brief Handle sample.
     * @param x Input value or array.
     * @return Result of sample.
     */
    double sample(double x) {
        const double y=b0*x+b1*x1+b2*x2-a1*y1-a2*y2;
        x2=x1;x1=x;y2=y1;y1=y;
        return y;
    }
};
/**
 * @brief Handle high Pass.
 * @param sr Sample rate in Hz.
 * @return Result of high Pass.
 */
Biquad highPass(double sr) {
    const double w=2*pi*38.13547087602444/sr;
    const double alpha=std::sin(w)/(2*0.5003270373238773);
    const double c=std::cos(w),a0=1+alpha;
    return {((1+c)/2)/a0,-(1+c)/a0,((1+c)/2)/a0,
        (-2*c)/a0,(1-alpha)/a0};
}
/**
 * @brief Handle high Shelf.
 * @param sr Sample rate in Hz.
 * @return Result of high Shelf.
 */
Biquad highShelf(double sr) {

    const double A=std::pow(10.0,3.999843853973347/40.0);
    const double w=2*pi*1681.974450955533/sr;
    const double c=std::cos(w), alpha=std::sin(w)/std::sqrt(2.0);
    const double root=2*std::sqrt(A)*alpha;
    const double a0=(A+1)-(A-1)*c+root;
    return {A*((A+1)+(A-1)*c+root)/a0,
            -2*A*((A-1)+(A+1)*c)/a0,
            A*((A+1)+(A-1)*c-root)/a0,
            2*((A-1)-(A+1)*c)/a0,
            ((A+1)-(A-1)*c-root)/a0};
}
/**
 * @brief Handle k Squared.
 * @param audio Input audio.
 * @return Result of k Squared.
 */
std::vector<double> kSquared(const Audio& audio) {
    std::vector<double> energy(audio.frames(),0.0);
    for(std::size_t ch=0;ch<audio.channels;ch++) {
        auto shelf=highShelf(audio.sampleRate), hp=highPass(audio.sampleRate);
        for(std::size_t i=0;i<audio.frames();i++) {
            const double x=audio.samples[i*audio.channels+ch];
            const double y=hp.sample(shelf.sample(x));
            energy[i]+=y*y/audio.channels;
        }
    }
    return energy;
}
/**
 * @brief Handle mean Db.
 * @param energy Energy.
 * @param a First input.
 * @param b Second input.
 * @return Result of mean Db.
 */
double meanDb(const std::vector<double>& energy,std::size_t a,std::size_t b) {
    if(a>=b || b>energy.size()) return -120.0;
    const double total=std::accumulate(energy.begin()+static_cast<std::ptrdiff_t>(a),
                                      energy.begin()+static_cast<std::ptrdiff_t>(b),0.0);
    return 10*std::log10(std::max(eps,total/(b-a)));
}
/**
 * @brief Handle plain Rms.
 * @param audio Input audio.
 * @param a First input.
 * @param b Second input.
 * @return Result of plain Rms.
 */
double plainRms(const Audio& audio,std::size_t a,std::size_t b) {
    if(a>=b || b>audio.frames()) return 0;
    double sum=0;
    for(std::size_t i=a*audio.channels;i<b*audio.channels;i++) {
        const double x=audio.samples[i]; sum+=x*x;
    }
    return std::sqrt(sum/((b-a)*audio.channels));
}
/**
 * @brief Handle sec To Frame.
 * @param sec Sec.
 * @param sr Sample rate in Hz.
 * @param end End.
 * @return Result of sec To Frame.
 */
std::size_t secToFrame(double sec,double sr,std::size_t end) {
    return std::min(end,static_cast<std::size_t>(std::max(0.0,sec)*sr));
}
struct EventRange {std::size_t start=0,end=0;};
/**
 * @brief Create Ranges.
 * @param onsets Onsets.
 * @param frames Audio frame count.
 * @param sampleRate Sample rate in Hz.
 * @param modelFrameMs Model Frame Ms.
 * @return Result of make Ranges.
 */
std::vector<EventRange> makeRanges(const std::vector<SitarOnset>& onsets,
                                  std::size_t frames,double sampleRate,double modelFrameMs) {
    std::vector<std::size_t> starts;
    for(const auto& onset:onsets) {
        const auto f=secToFrame(onset.frame*modelFrameMs/1000.0,sampleRate,frames);
        if(f<frames && (starts.empty() || starts.back()!=f)) starts.push_back(f);
    }
    std::sort(starts.begin(),starts.end());
    starts.erase(std::unique(starts.begin(),starts.end()),starts.end());
    if(starts.empty() || starts.front()!=0) starts.insert(starts.begin(),0);
    std::vector<EventRange> ranges;
    for(std::size_t i=0;i<starts.size();i++) {
        const auto end=i+1<starts.size()?starts[i+1]:frames;
        if(starts[i]<end) ranges.push_back({starts[i],end});
    }
    return ranges;
}
/**
 * @brief Handle mel.
 * @param f F.
 * @return Result of mel.
 */
double mel(double f) {return 2595*std::log10(1+f/700);}
/**
 * @brief Handle hz From Mel.
 * @param m M.
 * @return Result of hz From Mel.
 */
double hzFromMel(double m) {return 700*(std::pow(10,m/2595)-1);}
struct MelGrid {
    std::array<double,bands> centers{};
    std::vector<std::array<double,bands>> weights;
};
/**
 * @brief Create Mel Grid.
 * @param sr Sample rate in Hz.
 * @return Result of make Mel Grid.
 */
MelGrid makeMelGrid(double sr) {
    MelGrid grid;
    const auto low=mel(70.0),high=mel(std::min(7500.0,sr/2-100.0));
    std::array<double,bands+2> edges{};
    for(std::size_t k=0;k<edges.size();k++) edges[k]=hzFromMel(low+(high-low)*k/(bands+1));
    for(std::size_t k=0;k<bands;k++) grid.centers[k]=edges[k+1];
    grid.weights.resize(fftSize/2+1);
    for(std::size_t bin=0;bin<=fftSize/2;bin++) {
        const double f=bin*sr/fftSize;
        for(std::size_t k=0;k<bands;k++) {
            if(f>=edges[k] && f<=edges[k+1])
                grid.weights[bin][k]=(f-edges[k])/(edges[k+1]-edges[k]);
            else if(f>edges[k+1] && f<=edges[k+2])
                grid.weights[bin][k]=(edges[k+2]-f)/(edges[k+2]-edges[k+1]);
        }
    }
    return grid;
}
/**
 * @brief Handle hann.
 * @return Result of hann.
 */
std::vector<double> hann() {
    std::vector<double> window(fftSize);
    for(std::size_t i=0;i<fftSize;i++)
        window[i]=std::sqrt(0.5-0.5*std::cos(2*pi*(i+0.5)/fftSize));
    return window;
}
/**
 * @brief Handle spectral Profile.
 * @param a First input.
 * @param r R.
 * @param grid Grid.
 * @param window Window.
 * @return Result of spectral Profile.
 */
std::array<double,bands> spectralProfile(const Audio& a,EventRange r,
                                          const MelGrid& grid,const std::vector<double>& window) {
    std::array<double,bands> power{};
    const double duration=(r.end-r.start)/static_cast<double>(a.sampleRate);
    if(duration<0.02) return power;
    const std::array<double,4> positions{0.14,0.34,0.56,0.76};
    std::vector<std::complex<double>> frame(fftSize);
    for(const auto frac:positions) {
        const auto center=r.start+static_cast<std::size_t>((r.end-r.start)*frac);
        for(std::size_t ch=0;ch<a.channels;ch++) {
            for(std::size_t k=0;k<fftSize;k++) {
                const auto at=static_cast<std::int64_t>(center)+static_cast<std::int64_t>(k)-static_cast<std::int64_t>(fftSize/2);
                const double v=(at>=0 && static_cast<std::size_t>(at)<a.frames())?
                    a.samples[static_cast<std::size_t>(at)*a.channels+ch]:0;
                frame[k]={v*window[k],0};
            }
            fft(frame);
            for(std::size_t f=1;f<=fftSize/2;f++) {
                const double e=std::norm(frame[f]);
                for(std::size_t b=0;b<bands;b++) power[b]+=e*grid.weights[f][b];
            }
        }
    }
    return power;
}
/**
 * @brief Create Spectral Eq.
 * @param dry Dry.
 * @param wet Wet.
 * @param r R.
 * @param grid Grid.
 * @param window Window.
 * @param pitchHz Pitch Hz.
 * @param opt Opt.
 * @return Result of make Spectral Eq.
 */
std::array<double,bands> makeSpectralEq(const Audio& dry,const Audio& wet,
    EventRange r,const MelGrid& grid,const std::vector<double>& window,
    double pitchHz,const PerceptualSettings& opt) {
    std::array<double,bands> eq{};
    const auto d=spectralProfile(dry,r,grid,window);
    const auto w=spectralProfile(wet,r,grid,window);
    const double dsum=std::accumulate(d.begin(),d.end(),0.0);
    const double wsum=std::accumulate(w.begin(),w.end(),0.0);
    for(std::size_t b=0;b<bands;b++) {
        double correction=0;


        const double dshare=d[b]/std::max(eps,dsum);
        const double wshare=w[b]/std::max(eps,wsum);
        if(dshare>0.0004 && wshare>0.0004) {
            correction=opt.melBlend*10.0*std::log10(dshare/wshare);
        }
        if(opt.mode==PerceptualMode::Enhanced) {
            const double f=grid.centers[b];
            const double fundamental=std::exp(-0.5*std::pow(std::log(f/std::max(40.0,pitchHz))/0.39,2));
            const double second=std::exp(-0.5*std::pow(std::log(f/(2*std::max(40.0,pitchHz)))/0.45,2));
            const double presence=std::exp(-0.5*std::pow(std::log(f/3100.0)/0.58,2));
            correction+=opt.fundamentalBoostDb*(fundamental+0.35*second)
                        -opt.presenceCutDb*presence;
        }
        eq[b]=std::clamp(correction,-opt.maximumBandDb,opt.maximumBandDb);
    }

    auto smoothed=eq;
    for(std::size_t b=0;b<bands;b++) {
        const auto prev=eq[b?b-1:b];
        const auto next=eq[b+1<bands?b+1:b];
        smoothed[b]=0.20*prev+0.60*eq[b]+0.20*next;
    }
    return smoothed;
}


/**
 * @brief Handle stft Equalize.
 * @param wet Wet.
 * @param ranges Ranges.
 * @param eq Eq.
 * @param grid Grid.
 * @param window Window.
 * @return Result of stft Equalize.
 */
Audio stftEqualize(const Audio& wet,const std::vector<EventRange>& ranges,
                   const std::vector<std::array<double,bands>>& eq,
                   const MelGrid& grid,const std::vector<double>& window) {
    Audio out=wet;
    out.samples.assign(wet.samples.size(),0.0f);
    std::vector<double> weighted(wet.samples.size(),0.0);
    std::vector<double> normalization(wet.frames(),0.0);


    std::vector<std::vector<double>> gains(eq.size(),std::vector<double>(fftSize/2+1,1.0));
    for(std::size_t e=0;e<eq.size();e++) {
        for(std::size_t bin=0;bin<=fftSize/2;bin++) {
            double weight=0,sum=0;
            for(std::size_t b=0;b<bands;b++) {
                weight+=grid.weights[bin][b];
                sum+=grid.weights[bin][b]*eq[e][b];
            }
            gains[e][bin]=weight>1e-9 ? std::pow(10.0,(sum/weight)/20.0):1.0;
        }
    }
    std::vector<std::complex<double>> block(fftSize);
    std::size_t evt=0;
    for(std::int64_t center=0;center<static_cast<std::int64_t>(wet.frames())+static_cast<std::int64_t>(fftSize/2);
        center+=fftHop) {
        const auto ctr=static_cast<std::size_t>(std::max<std::int64_t>(0,center));
        while(evt+1<ranges.size() && ctr>=ranges[evt].end) ++evt;


        const auto transition=static_cast<std::size_t>(0.060*wet.sampleRate);
        const double blend=evt>0 && transition>0 ?
            std::clamp(static_cast<double>(ctr-ranges[evt].start)/transition,0.0,1.0):1.0;
        for(std::size_t ch=0;ch<wet.channels;ch++) {
            for(std::size_t i=0;i<fftSize;i++) {
                const auto at=center+static_cast<std::int64_t>(i)-static_cast<std::int64_t>(fftSize/2);
                const double x=(at>=0 && static_cast<std::size_t>(at)<wet.frames())?
                    wet.samples[static_cast<std::size_t>(at)*wet.channels+ch]:0.0;
                block[i]={x*window[i],0};
            }
            fft(block);
            for(std::size_t bin=0;bin<=fftSize/2;bin++) {
                const double gain=evt>0 ?
                    (1.0-blend)*gains[evt-1][bin]+blend*gains[evt][bin]:gains[evt][bin];
                block[bin]*=gain;
                if(bin>0 && bin<fftSize/2) block[fftSize-bin]*=gain;
            }
            fft(block,true);
            for(std::size_t i=0;i<fftSize;i++) {
                const auto at=center+static_cast<std::int64_t>(i)-static_cast<std::int64_t>(fftSize/2);
                if(at<0 || static_cast<std::size_t>(at)>=wet.frames()) continue;
                const auto pos=static_cast<std::size_t>(at);
                weighted[pos*wet.channels+ch]+=block[i].real()*window[i];
                if(ch==0) normalization[pos]+=window[i]*window[i];
            }
        }
    }
    for(std::size_t i=0;i<wet.frames();i++) {
        const double n=std::max(1e-10,normalization[i]);
        for(std::size_t ch=0;ch<wet.channels;ch++)
            out.samples[i*wet.channels+ch]=static_cast<float>(weighted[i*wet.channels+ch]/n);
    }
    return out;
}
}

/**
 * @brief Parse Perceptual Mode.
 * @param name Name or identifier.
 * @return Result of parse Perceptual Mode.
 */
PerceptualMode parsePerceptualMode(const std::string& name) {
    if(name=="off") return PerceptualMode::Off;
    if(name=="loudness") return PerceptualMode::Loudness;
    if(name=="hybrid") return PerceptualMode::Hybrid;
    if(name=="enhanced") return PerceptualMode::Enhanced;
    throw std::invalid_argument("--perceptual-mode expects off, loudness, hybrid, enhanced");
}
/**
 * @brief Handle perceptual Mode Name.
 * @param mode Mode.
 * @return Result of perceptual Mode Name.
 */
std::string perceptualModeName(PerceptualMode mode) {
    switch(mode) {
        case PerceptualMode::Off:return "off";
        case PerceptualMode::Loudness:return "loudness";
        case PerceptualMode::Hybrid:return "hybrid";
        case PerceptualMode::Enhanced:return "enhanced";
    }
    return "unknown";
}
/**
 * @brief Validate Perceptual Settings.
 * @param o O.
 */
void validatePerceptualSettings(const PerceptualSettings& o) {
    if(!std::isfinite(o.loudnessStrength) || o.loudnessStrength<0 || o.loudnessStrength>1 ||
       !std::isfinite(o.maximumBoostDb) || o.maximumBoostDb<0 || o.maximumBoostDb>18 ||
       !std::isfinite(o.maximumCutDb) || o.maximumCutDb<0 || o.maximumCutDb>18 ||
       !std::isfinite(o.melBlend) || o.melBlend<0 || o.melBlend>1 ||
       !std::isfinite(o.maximumBandDb) || o.maximumBandDb<0 || o.maximumBandDb>12 ||
       !std::isfinite(o.fundamentalBoostDb) || o.fundamentalBoostDb<0 || o.fundamentalBoostDb>12 ||
       !std::isfinite(o.presenceCutDb) || o.presenceCutDb<0 || o.presenceCutDb>12 ||
       !std::isfinite(o.gainRampMs) || o.gainRampMs<0 || o.gainRampMs>1000 ||
       !std::isfinite(o.minimumEventMs) || o.minimumEventMs<0 || o.minimumEventMs>1000 ||
       !std::isfinite(o.minimumDryDb) || o.minimumDryDb<-120 || o.minimumDryDb>0)
        throw std::invalid_argument("Invalid perceptual timbre settings");
}
/**
 * @brief Handle approximate KWeighted Db.
 * @param audio Input audio.
 * @param begin Begin.
 * @param end End.
 * @return Result of approximate KWeighted Db.
 */
double approximateKWeightedDb(const Audio& audio,std::size_t begin,std::size_t end) {
    if(!audio.sampleRate || !audio.channels || begin>end || end>audio.frames())
        throw std::invalid_argument("Invalid K-weighted interval");
    return meanDb(kSquared(audio),begin,end);
}
/**
 * @brief Process Perceptual Timbre.
 * @param dry Dry.
 * @param wet Wet.
 * @param onsets Onsets.
 * @param modelFrameMs Model Frame Ms.
 * @param pitchHz Pitch Hz.
 * @param o O.
 * @return Result of process Perceptual Timbre.
 */
PerceptualResult processPerceptualTimbre(const Audio& dry,const Audio& wet,
    const std::vector<SitarOnset>& onsets,double modelFrameMs,double pitchHz,
    const PerceptualSettings& o) {
    validatePerceptualSettings(o);
    if(dry.sampleRate!=wet.sampleRate || dry.channels!=wet.channels ||
       dry.frames()!=wet.frames() || !dry.sampleRate || !dry.channels ||
       !std::isfinite(modelFrameMs) || modelFrameMs<=0 ||
       !std::isfinite(pitchHz) || pitchHz<=0)
        throw std::invalid_argument("Mismatched perceptual dry/wet inputs");
    PerceptualResult result{wet,{}};
    if(o.mode==PerceptualMode::Off || wet.frames()==0) return result;
    const auto ranges=makeRanges(onsets,wet.frames(),wet.sampleRate,modelFrameMs);
    std::vector<std::array<double,bands>> eq(ranges.size());
    if(o.mode==PerceptualMode::Hybrid || o.mode==PerceptualMode::Enhanced) {
        const auto grid=makeMelGrid(wet.sampleRate);
        const auto window=hann();
        for(std::size_t i=0;i<ranges.size();i++) {
            if(1000.0*(ranges[i].end-ranges[i].start)/wet.sampleRate < o.minimumEventMs ||
                20*std::log10(std::max(1e-8,plainRms(dry,ranges[i].start,ranges[i].end))) < o.minimumDryDb)
                continue;
            eq[i]=makeSpectralEq(dry,wet,ranges[i],grid,window,pitchHz,o);
        }
        result.audio=stftEqualize(wet,ranges,eq,grid,window);
    }
    const auto dryEnergy=kSquared(dry),wetEnergy=kSquared(result.audio);
    std::vector<double> gains(ranges.size(),1.0);
    result.events.reserve(ranges.size());
    for(std::size_t i=0;i<ranges.size();i++) {
        const auto& r=ranges[i];
        const auto skip=std::min(r.end,r.start+static_cast<std::size_t>(wet.sampleRate*0.020));
        const std::size_t a=skip+4<r.end ? skip:r.start;
        const auto dryDb=meanDb(dryEnergy,a,r.end);
        const auto wetDb=meanDb(wetEnergy,a,r.end);
        const bool eligible=(r.end>r.start && 1000.0*(r.end-r.start)/wet.sampleRate>=o.minimumEventMs &&
                             dryDb>o.minimumDryDb && wetDb>-90.0);
        double appliedDb=0,most=0;
        if(eligible) {
            appliedDb=std::clamp((dryDb-wetDb)*o.loudnessStrength,
                                 -o.maximumCutDb,o.maximumBoostDb);
            gains[i]=std::pow(10.0,appliedDb/20.0);
        }
        for(double v:eq[i]) most=std::max(most,std::abs(v));
        result.events.push_back({r.start/static_cast<double>(wet.sampleRate),
             r.end/static_cast<double>(wet.sampleRate),dryDb,wetDb,appliedDb,most,eligible});
    }
    double gain=1.0;
    const double alpha=o.gainRampMs>0 ? 1.0-std::exp(-1000.0/(o.gainRampMs*wet.sampleRate)):1.0;
    std::size_t event=0;
    for(std::size_t i=0;i<wet.frames();i++) {
        while(event+1<ranges.size() && i>=ranges[event].end) ++event;
        gain+=alpha*(gains[event]-gain);
        for(std::size_t ch=0;ch<wet.channels;ch++)
            result.audio.samples[i*wet.channels+ch]=
                static_cast<float>(result.audio.samples[i*wet.channels+ch]*gain);
    }
    return result;
}
}
