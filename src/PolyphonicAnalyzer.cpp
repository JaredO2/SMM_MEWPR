#include "polyphony/PolyphonicAnalyzer.h"
#include "polyphony/Fft.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <utility>

namespace polyphony {
namespace {
using Complex=std::complex<double>;
constexpr double pi=std::numbers::pi_v<double>;
/**
 * @brief Validate.
 * @param a First input.
 * @param c C.
 */
void validate(const Audio& a,const Config& c) {
    if(a.channels<1||a.channels>2||a.sampleRate<8000||a.samples.empty()||a.frames()==0||a.samples.size()%a.channels!=0) throw std::runtime_error("Empty or unsupported audio");
    if(c.fftSize<512 || c.fftSize>16384 || (c.fftSize&(c.fftSize-1))!=0) throw std::runtime_error("fftSize must be 512..16384, power-of-two");
    if(c.hopSize<1||c.hopSize>c.fftSize/2) throw std::runtime_error("hopSize must be 1..fftSize/2");
    if(c.firstPitch<12||c.lastPitch>108||c.lastPitch<c.firstPitch) throw std::runtime_error("Invalid pitch range [12,108]");
    if(c.maxPolyphony<1||c.maxPolyphony>16||c.maxStems<1||c.maxStems>64) throw std::runtime_error("Invalid voice limits");
    if(c.activationThreshold<=0||c.activationThreshold>=1) throw std::runtime_error("activationThreshold must lie in (0,1)");
    if(c.minimumFundamentalRatio<0||c.minimumFundamentalRatio>1||c.minimumTrackDurationMs<0) throw std::runtime_error("Invalid detector filter thresholds");
    if(c.fundamentalBoost<1.0 || c.fundamentalBoost>20.0 || !std::isfinite(c.fundamentalBoost))
        throw std::runtime_error("fundamentalBoost must be finite in [1,20]");
    if(c.jointResidualFloor<0.002 || c.jointResidualFloor>0.15 ||
       c.jointTemporalMs<0 || c.jointTemporalMs>2000)
        throw std::runtime_error("Invalid joint harmonic separation settings");
}
/**
 * @brief Handle hann.
 * @param n Count or length.
 * @return Result of hann.
 */
std::vector<double> hann(int n) {
    std::vector<double> w(static_cast<size_t>(n));
    for(int i=0;i<n;i++) w[static_cast<size_t>(i)]=0.5-0.5*std::cos(2*pi*i/n);
    return w;
}
/**
 * @brief Handle frame Count.
 * @param samples Audio sample buffer.
 * @param hop Hop.
 * @return Result of frame Count.
 */
size_t frameCount(size_t samples,int hop) {


    return samples/static_cast<size_t>(hop)+1;
}
/**
 * @brief Handle spectrum.
 * @param a First input.
 * @param frame Frame.
 * @param channel Channel.
 * @param n Count or length.
 * @param hop Hop.
 * @param win Win.
 * @param dst Destination object or path.
 */
void spectrum(const Audio& a,size_t frame,int channel,int n,int hop,const std::vector<double>& win,std::vector<Complex>& dst) {
    dst.assign(static_cast<size_t>(n),Complex{0.0,0.0});
    const auto center=static_cast<int64_t>(frame)*hop;
    const auto half=n/2;
    for(int t=0;t<n;t++) {
        auto pos=center+t-half;
        if(pos>=0&&static_cast<size_t>(pos)<a.frames()) {
            dst[static_cast<size_t>(t)]=Complex(a.samples[static_cast<size_t>(pos)*a.channels+static_cast<size_t>(channel)]*win[static_cast<size_t>(t)],0);
        }
    }
    fft(dst);
}
struct TemplateBank {
    int minPitch=0;
    int maxPitch=0;
    int nfft=0;
    int half=0;
    double sampleRate=0;
    std::vector<std::vector<std::pair<int,double>>> sparse;
    std::vector<std::vector<double>> gram;
    /**
     * @brief Initialize TemplateBank.
     * @param c C.
     * @param rate Rate.
     */
    explicit TemplateBank(const Config& c,double rate):minPitch(c.firstPitch),maxPitch(c.lastPitch),nfft(c.fftSize),half(c.fftSize/2),sampleRate(rate) {
        const int count=maxPitch-minPitch+1;
        sparse.resize(static_cast<size_t>(count));
        const double binHz=sampleRate/static_cast<double>(nfft);
        for(int p=0;p<count;p++) {
            auto& v=sparse[static_cast<size_t>(p)];
            std::vector<double> dense(static_cast<size_t>(half+1));
            const double f0=hzForPitch(minPitch+p);
            for(int harmonic=1; harmonic<=12 && harmonic*f0 < 0.95*sampleRate/2.0;harmonic++) {
                const double bin=harmonic*f0/binHz;
                const double width=std::max(1.1,0.75+0.06*harmonic);
                const double weight=std::pow(static_cast<double>(harmonic),-0.85);
                const int left=std::max(1,static_cast<int>(std::floor(bin-4*width)));
                const int right=std::min(half-1,static_cast<int>(std::ceil(bin+4*width)));
                for(int k=left;k<=right;k++) {
                    const double x=(k-bin)/width;
                    dense[static_cast<size_t>(k)]+=weight*std::exp(-0.5*x*x);
                }
            }
            double norm=0;
            for(double x:dense) norm+=x*x;
            norm=std::sqrt(std::max(norm,1e-30));
            for(int k=1;k<half;k++) if(dense[static_cast<size_t>(k)]>1e-9)
                v.emplace_back(k,dense[static_cast<size_t>(k)]/norm);
        }
        gram.assign(static_cast<size_t>(count),std::vector<double>(static_cast<size_t>(count),0.0));
        for(int p=0;p<count;p++) {
            std::vector<double> d(static_cast<size_t>(half+1),0.0);
            for(const auto& [bin,v]:sparse[static_cast<size_t>(p)]) d[static_cast<size_t>(bin)]=v;
            for(int q=0;q<count;q++) {
                double dot=0;
                for(const auto& [bin,v]:sparse[static_cast<size_t>(q)]) dot+=v*d[static_cast<size_t>(bin)];
                gram[static_cast<size_t>(p)][static_cast<size_t>(q)]=dot;
            }
        }
    }
    /**
     * @brief Infer.
     * @param spec Spec.
     * @param maxPolyphony Max Polyphony.
     * @param relativeThreshold Relative Threshold.
     * @param fundamentalRatio Fundamental Ratio.
     * @return Result of infer.
     */
    std::vector<double> infer(const std::vector<Complex>& spec,int maxPolyphony,double relativeThreshold,double fundamentalRatio) const {
        const auto count=sparse.size();
        std::vector<double> y(static_cast<size_t>(half+1));
        for(int k=0;k<=half;k++) y[static_cast<size_t>(k)]=std::abs(spec[static_cast<size_t>(k)]);
        std::vector<double> correlation(count,0.0);
        for(size_t p=0;p<count;p++)
            for(const auto& [bin,v]:sparse[p]) correlation[p]+=v*y[static_cast<size_t>(bin)];



        const double binHz=sampleRate/nfft;
        auto localPeak=[&](double frequency) {
            const int center=static_cast<int>(std::round(frequency/binHz));
            double m=0;
            for(int k=std::max(1,center-2);k<=std::min(half-1,center+2);k++) m=std::max(m,y[static_cast<size_t>(k)]);
            return m;
        };
        if(fundamentalRatio>0) {
            for(size_t p=0;p<count;p++) {
                const double f0=hzForPitch(minPitch+static_cast<int>(p));
                const double fundamental=localPeak(f0);
                double strongest=0;
                for(int h=1;h<=8&&h*f0<0.95*sampleRate/2.0;h++) strongest=std::max(strongest,localPeak(h*f0));
                if(fundamental<fundamentalRatio*strongest) correlation[p]=0;
            }
        }
        const double maximum=*std::max_element(correlation.begin(),correlation.end());
        if(maximum<=1e-12) return std::vector<double>(count);

        const double lambda=0.075*maximum;
        std::vector<double> x(count,0.0);
        for(int iteration=0;iteration<50;iteration++) {
            double delta=0;
            for(size_t p=0;p<count;p++) {
                double prediction=0;
                for(size_t q=0;q<count;q++) prediction+=gram[p][q]*x[q];
                const double update=std::max(0.0,x[p]+(correlation[p]-prediction-lambda)/std::max(gram[p][p],1e-9));
                delta=std::max(delta,std::abs(update-x[p]));
                x[p]=update;
            }
            if(delta<maximum*0.0001) break;
        }
        double peak=*std::max_element(x.begin(),x.end());
        std::vector<size_t> order(count);
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](size_t a,size_t b){return x[a]>x[b];});
        std::vector<double> limited(count,0.0);
        int accepted=0;
        for(size_t p:order) {
            if(x[p]<relativeThreshold*peak||accepted>=maxPolyphony) break;
            limited[p]=x[p]; accepted++;
        }
        return limited;
    }
};
struct FrameData {
    std::vector<Complex> spec;
    std::vector<double> activation;
    double rms=0;
};
}
/**
 * @brief Handle hz For Pitch.
 * @param pitchIndex Pitch Index.
 * @return Result of hz For Pitch.
 */
double hzForPitch(int pitchIndex) { return 440.0*std::pow(2.0,(pitchIndex-69.0)/12.0); }
/**
 * @brief Analyze.
 * @param input Input.
 * @param cfg Cfg.
 * @return Result of analyze.
 */
Analysis analyze(const Audio& input,const Config& cfg) {
    validate(input,cfg);
    const auto count=frameCount(input.frames(),cfg.hopSize);
    const auto pitches=static_cast<size_t>(cfg.lastPitch-cfg.firstPitch+1);
    const auto win=hann(cfg.fftSize);
    TemplateBank bank(cfg,static_cast<double>(input.sampleRate));
    std::vector<std::vector<double>> activations(pitches,std::vector<double>(count,0));
    std::vector<double> rms(count,0.0);
    std::vector<Complex> spec;
    double peakRms=0.0;
    for(size_t frame=0;frame<count;frame++) {
        spectrum(input,frame,0,cfg.fftSize,cfg.hopSize,win,spec);
        if(input.channels==2) {
            std::vector<Complex> right;
            spectrum(input,frame,1,cfg.fftSize,cfg.hopSize,win,right);
            for(size_t k=0;k<spec.size();k++) spec[k]=(spec[k]+right[k])*0.5;
        }
        double r=0;

        for(const auto& z:spec) r+=std::norm(z);
        r=std::sqrt(r/static_cast<double>(cfg.fftSize*cfg.fftSize)*8.0/3.0);
        rms[frame]=r;
        peakRms=std::max(peakRms,r);
        const auto values=bank.infer(spec,cfg.maxPolyphony,cfg.activationThreshold,cfg.minimumFundamentalRatio);
        for(size_t p=0;p<pitches;p++) activations[p][frame]=values[p];
    }
    const double silenceCutoff=peakRms*std::pow(10.0,cfg.silenceThresholdDb/20.0);
    for(size_t frame=0;frame<count;frame++) if(rms[frame]<silenceCutoff)
        for(size_t p=0;p<pitches;p++) activations[p][frame]=0;

    for(auto& values:activations) {
        const auto raw=values;
        for(size_t i=1;i+1<count;i++) {
            const int active=(raw[i-1]>0)+(raw[i]>0)+(raw[i+1]>0);
            if(active<2) values[i]=0;
        }
        if(!values.empty()) { values.front()=0;values.back()=0; }
    }
    std::vector<Track> all;
    for(size_t p=0;p<pitches;p++) {
        const auto sum=std::accumulate(activations[p].begin(),activations[p].end(),0.0);
        int longestRun=0, run=0;
        for(double a:activations[p]) {run=a>0?run+1:0;longestRun=std::max(longestRun,run);}
        const int minimumFrames=std::max(4,static_cast<int>(std::ceil(cfg.minimumTrackDurationMs*0.001*input.sampleRate/cfg.hopSize)));
        if(longestRun>=minimumFrames && sum>0) all.push_back(Track{cfg.firstPitch+static_cast<int>(p),hzForPitch(cfg.firstPitch+static_cast<int>(p)),sum,std::move(activations[p])});
    }
    std::sort(all.begin(),all.end(),[](const Track& a,const Track& b){return a.totalActivation>b.totalActivation;});
    if(all.size()>static_cast<size_t>(cfg.maxStems)) all.resize(static_cast<size_t>(cfg.maxStems));
    Analysis result;
    result.config=cfg;
    result.frameRate=static_cast<double>(input.sampleRate)/cfg.hopSize;
    result.frameRms=std::move(rms);
    result.tracks=std::move(all);
    size_t activeFrames=0;
    for(size_t i=0;i<count;i++) {
        for(const auto& t:result.tracks) if(t.activation[i]>0) {activeFrames++; break;}
    }
    result.estimatedActiveSeconds=activeFrames/result.frameRate;
    return result;
}
/**
 * @brief Handle reconstruct.
 * @param input Input.
 * @param analysis Analysis.
 * @param requestedThreads Requested Threads.
 * @return Result of reconstruct.
 */
Reconstruction reconstruct(const Audio& input,const Analysis& analysis,unsigned requestedThreads) {
    validate(input,analysis.config);
    const auto& cfg=analysis.config;
    const auto frameTotal=frameCount(input.frames(),cfg.hopSize);
    if(analysis.frameRms.size()!=frameTotal) throw std::runtime_error("Analysis does not match input duration");
    for(const auto& track:analysis.tracks)
        if(track.activation.size()!=frameTotal) throw std::runtime_error("Pitch track length does not match input duration");

    const auto win=hann(cfg.fftSize);
    const auto len=input.samples.size();
    Reconstruction out;
    out.residual={input.sampleRate,input.channels,std::vector<float>(len,0)};
    for(size_t t=0;t<analysis.tracks.size();t++)
        out.stems.push_back(Audio{input.sampleRate,input.channels,std::vector<float>(len,0)});

    const int half=cfg.fftSize/2;
    const auto totalComponents=out.stems.size()+1;
    const size_t bins=static_cast<size_t>(half+1);
    std::vector<double> norm(input.frames(),0.0);




    std::vector<std::vector<double>> profiles(analysis.tracks.size(),std::vector<double>(bins,0.0));
    const double binHz=static_cast<double>(input.sampleRate)/cfg.fftSize;
    for(size_t i=0;i<analysis.tracks.size();i++) {
        const double f0=analysis.tracks[i].frequencyHz;
        if(!(f0>0) || !std::isfinite(f0)) throw std::runtime_error("Invalid track frequency");
        const int maxH=std::min(12,static_cast<int>(std::floor((input.sampleRate/2.0)/f0)));
        for(int k=0;k<=half;k++) {
            const double freq=static_cast<double>(k)*input.sampleRate/cfg.fftSize;
            double strength=0;
            for(int h=1;h<=maxH;h++) {
                const double center=h*f0;
                const double width=std::max(1.1,0.75+0.06*h)*binHz;
                const double distance=(freq-center)/width;
                if(std::abs(distance)<4)
                    strength+=(h==1?cfg.fundamentalBoost:1.0)*std::pow(static_cast<double>(h),-0.85)*std::exp(-0.5*distance*distance);
            }
            profiles[i][static_cast<size_t>(k)]=strength;
        }
    }






    std::vector<std::vector<double>> jointFit;
    std::vector<std::vector<double>> jointConfidence;
    if(cfg.jointHarmonicSeparation && !analysis.tracks.empty()) {
        const size_t voices=analysis.tracks.size();
        std::vector<std::vector<double>> dictionary=profiles;
        for(auto& d:dictionary) {
            double normSquare=0;
            for(const double v:d) normSquare+=v*v;
            const double norm=std::sqrt(std::max(1e-20,normSquare));
            for(auto& v:d) v/=norm;
        }
        std::vector<std::vector<double>> gram(voices,std::vector<double>(voices,0.0));
        for(size_t i=0;i<voices;i++) for(size_t j=0;j<voices;j++)
            for(size_t k=1;k<bins-1;k++) gram[i][j]+=dictionary[i][k]*dictionary[j][k];
        jointFit.assign(frameTotal,std::vector<double>(voices,0.0));
        jointConfidence.assign(frameTotal,std::vector<double>(voices,0.0));
        std::vector<double> previous(voices,0.0), observed(voices), weights(voices);
        const double release=cfg.jointTemporalMs>0 ?
           std::exp(-1000.0*cfg.hopSize/(input.sampleRate*cfg.jointTemporalMs)) : 0.0;
        std::vector<Complex> mono,other;
        std::vector<double> magnitude(bins);
        for(size_t frame=0;frame<frameTotal;frame++) {
            spectrum(input,frame,0,cfg.fftSize,cfg.hopSize,win,mono);
            if(input.channels==2) {
                spectrum(input,frame,1,cfg.fftSize,cfg.hopSize,win,other);
                for(size_t k=0;k<bins;k++) mono[k]=(mono[k]+other[k])*0.5;
            }
            for(size_t k=0;k<bins;k++) magnitude[k]=std::abs(mono[k]);
            for(size_t i=0;i<voices;i++) {
                observed[i]=0.0;
                for(size_t k=1;k<bins-1;k++) observed[i]+=dictionary[i][k]*magnitude[k];
                const double center=analysis.tracks[i].frequencyHz/binHz;
                const int middle=std::clamp(static_cast<int>(std::lround(center)),1,half-1);
                double peak=0.0,near=0.0;
                for(int d=-1;d<=1;d++) {
                    const int k=std::clamp(middle+d,1,half-1);
                    peak=std::max(peak,magnitude[static_cast<size_t>(k)]);
                }



                for(int d=-7;d<=7;d++) if(std::abs(d)>=3) {
                    const int k=middle+d;
                    if(k>=1 && k<half) near=std::max(near,magnitude[static_cast<size_t>(k)]);
                }
                const double contrast=peak/(peak+0.45*near+1e-12);
                const double confidence=std::clamp((contrast-0.43)/0.57,0.0,1.0);
                jointConfidence[frame][i]=confidence;
                out.jointEvidence.push_back(JointEvidence{
                    static_cast<double>(frame)*cfg.hopSize/input.sampleRate,
                    analysis.tracks[i].pitchIndex, 0.0, peak,near,confidence});
            }
            const double scale=*std::max_element(observed.begin(),observed.end());
            if(scale>1e-12) {



                const double penalty=0.006*scale;
                const double regularization=0.22;
                for(int iteration=0;iteration<26;iteration++) for(size_t i=0;i<voices;i++) {
                    if(analysis.tracks[i].activation[frame]<=0) {weights[i]=0;continue;}
                    double cross=0;
                    for(size_t j=0;j<voices;j++) if(j!=i) cross+=gram[i][j]*weights[j];
                    const double x=(observed[i]-cross-penalty+
                                    regularization*previous[i])/
                                    (gram[i][i]+regularization);
                    weights[i]=std::max(0.0,x);
                }
                for(size_t i=0;i<voices;i++) {
                    if(analysis.tracks[i].activation[frame]<=0) {previous[i]=0;continue;}


                    const double alpha=weights[i]>previous[i] ? std::min(0.35,release) : release;
                    previous[i]=alpha*previous[i]+(1.0-alpha)*weights[i];
                }
            } else std::fill(previous.begin(),previous.end(),0.0);
            const double peakStrength=*std::max_element(previous.begin(),previous.end());
            double maxActivation=0;
            for(const auto& t:analysis.tracks) maxActivation=std::max(maxActivation,t.activation[frame]);
            for(size_t i=0;i<voices;i++) {


                const double neural=maxActivation>0 ?
                   analysis.tracks[i].activation[frame]/maxActivation : 0.0;
                const double fitted=peakStrength>1e-12 ? previous[i]/peakStrength : 0.0;



                jointFit[frame][i]=(0.38*neural+0.62*fitted)*
                    (0.48+0.52*jointConfidence[frame][i]);
                out.jointEvidence[frame*voices+i].fittedWeight=jointFit[frame][i];
            }
        }
    }






    const unsigned detected=std::max(1u,std::thread::hardware_concurrency());
    unsigned threadCount=(requestedThreads==0)?detected:requestedThreads;
    threadCount=std::clamp(threadCount,1u,64u);

    threadCount=std::min(threadCount,static_cast<unsigned>(std::max<size_t>(1,frameTotal/16)));
    const size_t tiles=std::min(input.frames(),static_cast<size_t>(threadCount)*2);
    const size_t tileFrames=(input.frames()+tiles-1)/tiles;
    const size_t tileSamples=((tileFrames+static_cast<size_t>(cfg.hopSize)-1)/cfg.hopSize)*cfg.hopSize;
    const size_t tileCount=(input.frames()+tileSamples-1)/tileSamples;

    std::atomic<size_t> nextTile{0};
    std::atomic<bool> stop{false};
    std::mutex exceptionMutex;
    std::exception_ptr firstError;
    auto worker=[&] {
        try {
            std::vector<std::vector<double>> masks(totalComponents,std::vector<double>(bins,0.0));
            std::vector<double> weights(totalComponents,0.0);
            std::vector<double> relative(analysis.tracks.size(),0.0);
            std::vector<Complex> spec,masked;
            masked.reserve(static_cast<size_t>(cfg.fftSize));
            while(!stop.load(std::memory_order_relaxed)) {
                const size_t tile=nextTile.fetch_add(1,std::memory_order_relaxed);
                if(tile>=tileCount) break;
                const size_t begin=tile*tileSamples;
                const size_t end=std::min(input.frames(),begin+tileSamples);
                for(size_t frame=0;frame<frameTotal;frame++) {
                    const auto center=static_cast<int64_t>(frame)*cfg.hopSize;

                    if(center-half>=static_cast<int64_t>(end)) break;
                    if(center+half<=static_cast<int64_t>(begin)) continue;

                    double maxActivation=0;
                    for(const auto& t:analysis.tracks)
                        maxActivation=std::max(maxActivation,t.activation[frame]);
                    if(maxActivation>0) {
                        const bool joint=cfg.jointHarmonicSeparation;
                        for(size_t i=0;i<analysis.tracks.size();i++)
                            relative[i]=joint ? jointFit[frame][i] :
                                analysis.tracks[i].activation[frame]/maxActivation;



                        std::vector<std::vector<double>> adaptive;
                        if(joint) {
                            adaptive.assign(analysis.tracks.size(),std::vector<double>(bins,0.0));
                            std::vector<Complex> observed;
                            spectrum(input,frame,0,cfg.fftSize,cfg.hopSize,win,observed);
                            if(input.channels==2) {
                                std::vector<Complex> right;
                                spectrum(input,frame,1,cfg.fftSize,cfg.hopSize,win,right);
                                for(size_t k=0;k<observed.size();k++) observed[k]=(observed[k]+right[k])*0.5;
                            }
                            for(size_t i=0;i<analysis.tracks.size();i++) {
                                if(relative[i]<=0.0001) continue;
                                const double f0=analysis.tracks[i].frequencyHz;
                                const int maxH=std::min(12,static_cast<int>(std::floor((input.sampleRate/2.0)/f0)));
                                for(int h=1;h<=maxH;h++) {
                                    const double expected=h*f0/binHz;
                                    if(expected>=half-2) continue;
                                    const int midpoint=std::clamp(static_cast<int>(std::lround(expected)),1,half-2);
                                    double corrected=expected;
                                    if(midpoint>1 && midpoint+1<half) {
                                        const double left=std::log1p(std::abs(observed[static_cast<size_t>(midpoint-1)]));
                                        const double mid=std::log1p(std::abs(observed[static_cast<size_t>(midpoint)]));
                                        const double right=std::log1p(std::abs(observed[static_cast<size_t>(midpoint+1)]));
                                        const double curvature=left-2.0*mid+right;
                                        if(curvature < -1e-7) {
                                            const double offset=0.5*(left-right)/curvature;
                                            corrected=std::clamp(midpoint+std::clamp(offset,-0.5,0.5),
                                                                 expected-0.7,expected+0.7);
                                        }
                                    }
                                    double width=std::clamp(0.92+0.055*h,0.95,1.42);
                                    if(h==1) {





                                        double neighbor=0.0;
                                        for(int delta:{-5,-4,4,5}) {
                                            const int at=midpoint+delta;
                                            if(at>=1&&at<half) neighbor=std::max(neighbor,std::abs(observed[static_cast<size_t>(at)]));
                                        }
                                        const double own=std::abs(observed[static_cast<size_t>(midpoint)]);
                                        const double dominance=std::clamp(own/(neighbor+1e-12),0.0,1.0);
                                        width*=0.66+0.34*dominance;
                                    }
                                    const double hweight=(h==1?cfg.fundamentalBoost:1.0)*
                                                         std::pow(static_cast<double>(h),-0.85);
                                    const int lo=std::max(1,static_cast<int>(std::floor(corrected-3.5*width)));
                                    const int hi=std::min(half-1,static_cast<int>(std::ceil(corrected+3.5*width)));
                                    for(int k=lo;k<=hi;k++) {
                                        const double distance=(k-corrected)/width;
                                        adaptive[i][static_cast<size_t>(k)]+=hweight*std::exp(-0.5*distance*distance);
                                    }
                                }
                            }
                        }
                        for(int k=0;k<=half;k++) {
                            weights.back()=joint?cfg.jointResidualFloor:0.075;
                            for(size_t i=0;i<analysis.tracks.size();i++)
                                weights[i]=relative[i]*(joint?adaptive[i][static_cast<size_t>(k)]:profiles[i][static_cast<size_t>(k)]);
                            const double sum=std::accumulate(weights.begin(),weights.end(),0.0);
                            for(size_t i=0;i<totalComponents;i++)
                                masks[i][static_cast<size_t>(k)]=weights[i]/sum;
                        }
                    } else {
                        for(size_t i=0;i<analysis.tracks.size();i++)
                            std::fill(masks[i].begin(),masks[i].end(),0.0);
                        std::fill(masks.back().begin(),masks.back().end(),1.0);
                    }



                    for(int channel=0;channel<input.channels;channel++) {
                        spectrum(input,frame,channel,cfg.fftSize,cfg.hopSize,win,spec);
                        for(size_t component=0;component<totalComponents;component++) {
                            masked.assign(static_cast<size_t>(cfg.fftSize),Complex{0,0});
                            for(int k=0;k<=half;k++)
                                masked[static_cast<size_t>(k)]=spec[static_cast<size_t>(k)]*masks[component][static_cast<size_t>(k)];
                            for(int k=1;k<half;k++)
                                masked[static_cast<size_t>(cfg.fftSize-k)]=std::conj(masked[static_cast<size_t>(k)]);
                            fft(masked,true);
                            auto& dst=component==out.stems.size()?out.residual:out.stems[component];
                            for(int t=0;t<cfg.fftSize;t++) {
                                const auto pos=center+t-half;
                                if(pos<static_cast<int64_t>(begin)||pos>=static_cast<int64_t>(end)) continue;
                                dst.samples[static_cast<size_t>(pos)*input.channels+static_cast<size_t>(channel)] +=
                                    static_cast<float>(masked[static_cast<size_t>(t)].real()*win[static_cast<size_t>(t)]);
                            }
                        }
                    }
                    for(int t=0;t<cfg.fftSize;t++) {
                        const auto pos=center+t-half;
                        if(pos>=static_cast<int64_t>(begin)&&pos<static_cast<int64_t>(end))
                            norm[static_cast<size_t>(pos)]+=win[static_cast<size_t>(t)]*win[static_cast<size_t>(t)];
                    }
                }
            }
        } catch(...) {
            stop.store(true,std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(exceptionMutex);
            if(!firstError) firstError=std::current_exception();
        }
    };

    if(threadCount==1) worker();
    else {
        std::vector<std::jthread> pool;
        pool.reserve(threadCount);
        for(unsigned i=0;i<threadCount;i++) pool.emplace_back(worker);
        pool.clear();
    }
    if(firstError) std::rethrow_exception(firstError);

    for(size_t p=0;p<input.frames();p++) {
        const auto normalizer=static_cast<float>(1.0/std::max(norm[p],1e-20));
        for(int ch=0;ch<input.channels;ch++) {
            const auto i=p*input.channels+static_cast<size_t>(ch);
            out.residual.samples[i]*=normalizer;
            for(auto& stem:out.stems) stem.samples[i]*=normalizer;
        }
    }
    out.mixture={input.sampleRate,input.channels,std::vector<float>(len,0)};
    double signal=0,noise=0;
    for(size_t i=0;i<len;i++) {
        double value=out.residual.samples[i];
        for(const auto& stem:out.stems) value+=stem.samples[i];
        out.mixture.samples[i]=static_cast<float>(value);
        const double err=value-input.samples[i];
        signal+=static_cast<double>(input.samples[i])*input.samples[i]; noise+=err*err;
        out.maxAbsoluteError=std::max(out.maxAbsoluteError,std::abs(err));
    }
    out.snrDb=noise==0?std::numeric_limits<double>::infinity():10.0*std::log10(std::max(signal,1e-30)/noise);
    return out;
}
}
