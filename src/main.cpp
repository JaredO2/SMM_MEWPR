#include "polyphony/PolyphonicAnalyzer.h"
#include "polyphony/BasicPitch.h"
#include "polyphony/Wav.h"
#include "polyphony/PerformanceExport.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs=std::filesystem;
using polyphony::Audio;
using polyphony::Analysis;
namespace {
/**
 * @brief Handle help.
 */
void help() {
    std::cout<<"SMM_MEWPR C++20 milestone (no MIDI)\n"
             <<"Usage:\n  polyphonic_demo input.wav output_dir [options]\n"
             <<"  polyphonic_demo --make-demo output_dir\n\n"
             <<"Options:\n"
             <<"  --first-pitch N       default 48 (C3); semitone index, A4=69\n"
             <<"  --last-pitch N        default 88 (E6)\n"
             <<"  --max-polyphony N     default 6; candidate simultaneous notes\n"
             <<"  --max-stems N         default 16; most prominent pitch tracks\n"
             <<"  --fft N               default 4096; power of two\n"
             <<"  --hop N               default 512\n"
             <<"  --threads N           reconstruction workers; 0=auto (default), 1=serial\n"
             <<"  --threshold F         default 0.20; relative activation threshold\n"
             <<"  --silence-db F        default -45; cutoff relative to peak RMS\n"
             <<"  --fundamental-ratio F default 0.10; reject weak-fundamental ghosts (0 disables)\n"
             <<"  --min-duration-ms F   default 75; minimum pitch-track activity\n"
             <<"  --detector spectral|basicpitch  default spectral\n"
             <<"  --model PATH          path to official Spotify nmp.onnx (required for basicpitch)\n"
             <<"  --onset-threshold F   default 0.5 for Basic Pitch\n"
             <<"  --frame-threshold F   default 0.3 for Basic Pitch\n"
             <<"  --neural-decoder legacy|hysteresis (default legacy)\n"
             <<"  --continuation-threshold F  default 0.14 (hysteresis only)\n"
             <<"  --neural-gap-frames N  default 3\n"
             <<"  --export-neural-evidence on|off  default off; all 88 pitch bins\n"
             <<"  --neural-min-duration-ms F default 127.7\n"
             <<"  --stem-activity raw|sustain default raw; sustain holds note masks through neural dropouts\n"
             <<"  --stem-tail-ms F    default 2200 (sustain mode only)\n"
             <<"  --stem-release-ms F default 1100 (sustain mode only)\n"
             <<"  --stem-hold-floor F default 0.45 (sustain mode only)\n"
             <<"  --fundamental-boost F default 1.0; 2.5 favors fundamental over shared overtones\n"
             <<"  --allow-pitches CSV  e.g. C4,C5,G4; for a CROPPED diagnostic chord only\n"
             <<"  --separation fixed|joint default fixed; joint = fitted adaptive harmonic masks\n"
             <<"  --joint-residual-floor F default 0.025; residual background mask weight\n"
             <<"  --joint-temporal-ms F default 90; fitted note release smoothing\n"
             <<"  --reuse-activations PATH reuse a prior pitch_activations.csv (no ONNX needed)\n"
             <<"  --sitar-exe PATH     Native DDSPNativeSitar executable, built in ddsp-vst\n"
             <<"  --export-performance PLAN.csv SOURCE.wav OUT.json  export accepted M3.19 note schedule\n"
             <<"      [--performance-id ID] [--frame-seconds 0.02]\n"
             <<"      [--plan-meta PLAN.json] [--controls-csv measured_controls.csv]\n"
             <<"      This standalone operation does not run MIR or alter existing synthesis.\n"
             <<"  --sitar-model PATH   Sitar.tflite, mandatory with --sitar-exe\n"
             <<"  --sitar-residual-gain F default 0.25, 0..1\n"
             <<"  --sitar-envelope-match F default 0.80, 0..1\n";
}
/**
 * @brief Handle pitch Label.
 * @param value Value to process.
 * @return Result of pitch Label.
 */
std::string pitchLabel(int value) {
    static constexpr const char* names[]={"C","Cs","D","Ds","E","F","Fs","G","Gs","A","As","B"};
    return std::string(names[((value%12)+12)%12])+std::to_string(value/12-1);
}

/**
 * @brief Parse Pitch Name.
 * @param input Input.
 * @return Result of parse Pitch Name.
 */
int parsePitchName(const std::string& input) {
    static constexpr const char* names[]={"C","Cs","D","Ds","E","F","Fs","G","Gs","A","As","B"};
    const auto split=input.find_first_of("0123456789-");
    if(split==std::string::npos || split==0) throw std::runtime_error("Invalid pitch in --allow-pitches: "+input);
    const std::string note=input.substr(0,split);
    int semitone=-1;
    for(int k=0;k<12;k++) if(note==names[k]) {semitone=k;break;}
    if(semitone<0) throw std::runtime_error("Invalid pitch name: "+input);
    const std::string octaveText=input.substr(split);
    size_t end=0;
    const int octave=std::stoi(octaveText,&end);
    if(end!=octaveText.size()) throw std::runtime_error("Invalid pitch octave: "+input);
    return (octave+1)*12+semitone;
}
/**
 * @brief Parse Allowed Pitches.
 * @param csv Csv.
 * @return Result of parse Allowed Pitches.
 */
std::vector<int> parseAllowedPitches(const std::string& csv) {
    std::vector<int> result;
    size_t pos=0;
    while(pos<csv.size()) {
        const auto comma=csv.find(',',pos);
        const auto token=csv.substr(pos,comma==std::string::npos?std::string::npos:comma-pos);
        result.push_back(parsePitchName(token));
        if(comma==std::string::npos) break;
        pos=comma+1;
    }
    if(result.empty()) throw std::runtime_error("--allow-pitches needs at least one pitch");
    std::sort(result.begin(),result.end());
    result.erase(std::unique(result.begin(),result.end()),result.end());
    return result;
}

/**
 * @brief Write Csv.
 * @param dir Dir.
 * @param analysis Analysis.
 */
void writeCsv(const fs::path& dir,const Analysis& analysis) {
    {
        std::ofstream out(dir/"pitch_activations.csv");
        out<<"time_s,pitch_hz,pitch_label,activation,frame_rms\n"<<std::setprecision(10);
        for(size_t frame=0;frame<analysis.frameRms.size();frame++)
            for(const auto& track:analysis.tracks)
                if(track.activation[frame]>0)
                    out<<frame/analysis.frameRate<<','<<track.frequencyHz<<','<<pitchLabel(track.pitchIndex)<<','
                       <<track.activation[frame]<<','<<analysis.frameRms[frame]<<'\n';
    }
    {
        std::ofstream out(dir/"note_events.csv");
        out<<"pitch_label,pitch_hz,start_s,end_s,duration_s,mean_activation\n"<<std::setprecision(10);
        for(const auto& track:analysis.tracks) {
            size_t i=0;
            while(i<track.activation.size()) {
                while(i<track.activation.size()&&track.activation[i]<=0) ++i;
                const size_t start=i;
                while(i<track.activation.size()&&track.activation[i]>0) ++i;
                const size_t end=i;
                const auto minFrames=static_cast<size_t>(std::max(4.0,std::ceil(analysis.config.minimumTrackDurationMs*0.001*analysis.frameRate)));
                if(end>start&&end-start>=minFrames) {
                    double mean=0;
                    for(size_t j=start;j<end;j++) mean+=track.activation[j];
                    mean/=static_cast<double>(end-start);
                    const double a=start/analysis.frameRate,b=end/analysis.frameRate;
                    out<<pitchLabel(track.pitchIndex)<<','<<track.frequencyHz<<','<<a<<','<<b<<','<<b-a<<','<<mean<<'\n';
                }
            }
        }
    }
}
/**
 * @brief Write Stem Energy Diagnostics.
 * @param dir Dir.
 * @param analysis Analysis.
 * @param reconstruction Reconstruction.
 */
void writeStemEnergyDiagnostics(const fs::path& dir,const Analysis& analysis,
                                const polyphony::Reconstruction& reconstruction) {
    std::ofstream out(dir/"stem_energy_diagnostics.csv");
    out<<"time_s,pitch_label,pitch_hz,activation,stem_rms_dbfs\n"<<std::setprecision(9);
    if(reconstruction.stems.empty()) return;
    const auto rate=reconstruction.stems.front().sampleRate;
    const auto channels=static_cast<size_t>(reconstruction.stems.front().channels);
    const size_t length=reconstruction.stems.front().frames();
    const size_t block=std::max<size_t>(1,rate/20);
    for(size_t start=0;start<length;start+=block) {
        const size_t end=std::min(start+block,length);
        const double seconds=static_cast<double>(start)/rate;
        const size_t activationIndex=std::min(analysis.frameRms.size()-1,
                                             static_cast<size_t>(seconds*analysis.frameRate));
        for(size_t voice=0;voice<reconstruction.stems.size();voice++) {
            const auto& stem=reconstruction.stems[voice];
            double power=0.0;
            for(size_t k=start;k<end;k++)
                for(size_t ch=0;ch<channels;ch++) {
                    const double v=stem.samples[k*channels+ch];
                    power+=v*v;
                }
            const double rms=std::sqrt(power/std::max<size_t>(1,(end-start)*channels));
            const double dbfs=20.0*std::log10(std::max(rms,1e-12));
            out<<seconds<<','<<pitchLabel(analysis.tracks[voice].pitchIndex)<<','
               <<analysis.tracks[voice].frequencyHz<<','
               <<analysis.tracks[voice].activation[activationIndex]<<','<<dbfs<<'\n';
        }
    }
}

/**
 * @brief Read Saved Activations.
 * @param filename Filename.
 * @param input Input.
 * @param cfg Cfg.
 * @return Result of read Saved Activations.
 */
polyphony::Analysis readSavedActivations(const fs::path& filename,
                                          const Audio& input,
                                          const polyphony::Config& cfg) {
    std::ifstream csv(filename);
    if(!csv) throw std::runtime_error("Cannot read saved activation CSV: "+filename.string());
    std::string header;
    if(!std::getline(csv,header)) throw std::runtime_error("Empty activation CSV");
    if(!header.empty() && header.back()=='\r') header.pop_back();
    if(header!="time_s,pitch_hz,pitch_label,activation,frame_rms")
        throw std::runtime_error("Expected original pitch_activations.csv header");
    polyphony::Analysis result;
    result.config=cfg;
    result.frameRate=static_cast<double>(input.sampleRate)/cfg.hopSize;
    const size_t frames=input.frames()/static_cast<size_t>(cfg.hopSize)+1;
    result.frameRms.assign(frames,0.0);
    std::map<int,polyphony::Track> tracks;
    std::string line;
    while(std::getline(csv,line)) {
        if(line.empty()) continue;
        std::istringstream in(line);
        std::string parts[5];
        for(auto& part:parts) if(!std::getline(in,part,','))
            throw std::runtime_error("Invalid activation CSV row: "+line);
        const double seconds=std::stod(parts[0]);
        const int pitch=parsePitchName(parts[2]);
        const double activation=std::stod(parts[3]);
        const double rms=std::stod(parts[4]);
        if(seconds<0 || !std::isfinite(seconds) || !std::isfinite(activation) ||
            !std::isfinite(rms) || activation<0 || rms<0)
            throw std::runtime_error("Invalid numeric field in saved activation CSV");
        const auto index=static_cast<size_t>(std::llround(seconds*result.frameRate));
        if(index>=frames) throw std::runtime_error("Saved activations exceed input audio duration");
        if(pitch<cfg.firstPitch || pitch>cfg.lastPitch) continue;
        auto [it,inserted]=tracks.try_emplace(pitch);
        if(inserted) {
            it->second.pitchIndex=pitch;
            it->second.frequencyHz=polyphony::hzForPitch(pitch);
            it->second.activation.assign(frames,0.0);
        }
        it->second.activation[index]=std::max(it->second.activation[index],activation);
        result.frameRms[index]=std::max(result.frameRms[index],rms);
    }
    for(auto& [pitch,track]:tracks) {
        track.totalActivation=std::accumulate(track.activation.begin(),track.activation.end(),0.0);
        if(track.totalActivation>0) result.tracks.push_back(std::move(track));
    }
    std::sort(result.tracks.begin(),result.tracks.end(),[](const auto& a,const auto& b){
        return a.totalActivation>b.totalActivation;
    });
    if(result.tracks.size()>static_cast<size_t>(cfg.maxStems)) result.tracks.resize(cfg.maxStems);
    if(result.tracks.empty()) throw std::runtime_error("No active pitches in saved CSV");
    size_t active=0;
    for(size_t t=0;t<frames;t++) {
        for(const auto& track:result.tracks) if(track.activation[t]>0) {++active;break;}
    }
    result.estimatedActiveSeconds=active/result.frameRate;
    return result;
}
/**
 * @brief Write Joint Diagnostics.
 * @param dir Dir.
 * @param result Result.
 */
void writeJointDiagnostics(const fs::path& dir,const polyphony::Reconstruction& result) {
    if(result.jointEvidence.empty()) return;
    std::ofstream f(dir/"joint_harmonic_diagnostics.csv");
    f<<"time_s,pitch_label,pitch_hz,fitted_mask_weight,fundamental_peak,neighbor_peak,spectral_confidence\n"
     <<std::setprecision(10);
    for(const auto& row:result.jointEvidence) {
        f<<row.timeSeconds<<','<<pitchLabel(row.pitchIndex)<<','
         <<polyphony::hzForPitch(row.pitchIndex)<<','<<row.fittedWeight<<','
         <<row.fundamentalPeak<<','<<row.neighborPeak<<','<<row.spectralConfidence<<'\n';
    }
}
/**
 * @brief Create Demo.
 * @return Result of make Demo.
 */
Audio makeDemo() {
    const uint32_t rate=44100;
    const double duration=2.4;
    const size_t n=static_cast<size_t>(rate*duration);
    Audio a{rate,1,std::vector<float>(n)};
    struct Note {double hz; double start; double end; double amplitude;};
    const std::vector<Note> notes={
        {polyphony::hzForPitch(60),0.20,1.15,0.20},
        {polyphony::hzForPitch(64),0.20,1.15,0.18},
        {polyphony::hzForPitch(67),0.20,1.15,0.16},
        {polyphony::hzForPitch(62),1.30,2.18,0.22},
        {polyphony::hzForPitch(65),1.30,2.18,0.16},
        {polyphony::hzForPitch(69),1.30,2.18,0.12}
    };
    for(size_t i=0;i<n;i++) {
        const double time=static_cast<double>(i)/rate;
        double sum=0;
        for(const auto& note:notes) {
            if(time<note.start||time>=note.end) continue;
            const double age=time-note.start;
            const double remain=note.end-time;
            const double envelope=std::min(1.0,age/0.012)*std::min(1.0,remain/0.070)*std::exp(-0.5*age);
            const double phase=2*std::numbers::pi*note.hz*age;
            sum+=note.amplitude*envelope*(std::sin(phase)+0.38*std::sin(2*phase)+0.16*std::sin(3*phase));
        }
        a.samples[i]=static_cast<float>(sum);
    }
    return a;
}
}
/**
 * @brief Execute the command-line entry point.
 * @param argc Argc.
 * @param argv Command-line arguments.
 * @return Result of main.
 */
int main(int argc,char** argv) {
    try {
        if(argc==2 && std::string(argv[1])=="--timing-clock-version") {std::cout << "i332-window-clock-v3-verified\n";return 0;}
        if(argc<2) {help();return 2;}
        if(std::string(argv[1])=="--help"||std::string(argv[1])=="-h") {help();return 0;}
        if(std::string(argv[1])=="--export-performance") {
            if(argc<5) {help();return 2;}
            const fs::path plan=argv[2],sourcePath=argv[3],out=argv[4];
            fs::path metadata,controls;
            std::string performanceId=plan.stem().string();
            double frameSeconds=0.02;
            for(int i=5;i<argc;i+=2) {
                if(i+1>=argc)throw std::runtime_error("Expected value for export option: "+std::string(argv[i]));
                const std::string opt=argv[i],value=argv[i+1];
                if(opt=="--performance-id")performanceId=value;
                else if(opt=="--frame-seconds")frameSeconds=polyphony::m320bridge::finiteDouble(value);
                else if(opt=="--plan-meta")metadata=value;
                else if(opt=="--controls-csv")controls=value;
                else throw std::runtime_error("Unknown performance export option: "+opt);
            }

            const auto source=polyphony::loadWav(sourcePath);
            const auto imported=polyphony::m320bridge::importPlan(
                plan,sourcePath,performanceId,static_cast<int>(source.sampleRate),
                static_cast<std::int64_t>(source.frames()),frameSeconds,metadata);
            const auto serialized=polyphony::m320bridge::json(imported);

            std::string controlsSerialized;
            fs::path controlOutput;
            if(!controls.empty()) {
                const auto measured=polyphony::m320bridge::importControls(controls,imported);
                controlsSerialized=polyphony::m320bridge::controlsJson(
                    measured,imported,polyphony::m320bridge::sha256(serialized));
                controlOutput=out.parent_path()/(out.stem().string()+".controls.json");
                polyphony::m320bridge::require(!fs::exists(controlOutput),"controls output already exists");
            }
            polyphony::m320bridge::writeNewFile(out,serialized);
            if(!controlsSerialized.empty())polyphony::m320bridge::writeNewFile(controlOutput,controlsSerialized);
            std::cout<<"M3.20 performance exported: "<<out.string()<<"; events="
                     <<imported.performance.events.size()<<"; source frames="<<source.frames()
                     <<"; tails beyond source="<<imported.truncated_tails<<"\n";
            if(!controlsSerialized.empty())std::cout<<"Measured controls: "<<controlOutput.string()<<"\n";
            return 0;
        }
        fs::path output,inputPath;
        bool demo=false, exportNeuralEvidence=false;
        polyphony::Config cfg;
        polyphony::BasicPitchConfig neuralCfg;
        std::string detector="spectral";
        fs::path onnxModel;
        fs::path sitarExe, sitarTflite, activationCsv;
        double sitarResidualGain=0.25;
        double sitarEnvelopeMatch=0.8;
        bool userFirstPitch=false, userLastPitch=false;
        std::vector<int> allowedPitches;
        unsigned reconstructionThreads=0;
        if(std::string(argv[1])=="--make-demo") {
            if(argc<3) {help();return 2;}
            output=argv[2];demo=true;
        } else {
            if(argc<3) {help();return 2;}
            inputPath=argv[1];output=argv[2];
        }
        {
            for(int i=3;i<argc;i++) {
                if(i+1>=argc) throw std::runtime_error("Expected value for "+std::string(argv[i]));
                const std::string option=argv[i++];
                const std::string value=argv[i];
                if(option=="--first-pitch") {cfg.firstPitch=std::stoi(value);userFirstPitch=true;}
                else if(option=="--last-pitch") {cfg.lastPitch=std::stoi(value);userLastPitch=true;}
                else if(option=="--max-polyphony") cfg.maxPolyphony=std::stoi(value);
                else if(option=="--max-stems") cfg.maxStems=std::stoi(value);
                else if(option=="--fft") cfg.fftSize=std::stoi(value);
                else if(option=="--hop") cfg.hopSize=std::stoi(value);
                else if(option=="--threads" || option=="--reconstruct-threads") {
                    const int parsed=std::stoi(value);
                    if(parsed<0 || parsed>64) throw std::runtime_error("--threads must be in [0,64]");
                    reconstructionThreads=static_cast<unsigned>(parsed);
                }
                else if(option=="--threshold") cfg.activationThreshold=std::stod(value);
                else if(option=="--silence-db") cfg.silenceThresholdDb=std::stod(value);
                else if(option=="--fundamental-ratio") cfg.minimumFundamentalRatio=std::stod(value);
                else if(option=="--min-duration-ms") cfg.minimumTrackDurationMs=std::stod(value);
                else if(option=="--detector") detector=value;
                else if(option=="--model") onnxModel=value;
                else if(option=="--sitar-exe") sitarExe=value;
                else if(option=="--sitar-model") sitarTflite=value;
                else if(option=="--sitar-residual-gain") sitarResidualGain=std::stod(value);
                else if(option=="--sitar-envelope-match") sitarEnvelopeMatch=std::stod(value);
                else if(option=="--onset-threshold") neuralCfg.onsetThreshold=std::stof(value);
                else if(option=="--frame-threshold") neuralCfg.frameThreshold=std::stof(value);
                else if(option=="--neural-decoder") {
                    if(value!="legacy" && value!="hysteresis") throw std::runtime_error("Unknown neural decoder");
                    neuralCfg.hysteresis=value=="hysteresis";
                }
                else if(option=="--continuation-threshold") neuralCfg.continuationThreshold=std::stof(value);
                else if(option=="--neural-gap-frames") neuralCfg.gapToleranceFrames=std::stoi(value);
                else if(option=="--export-neural-evidence") {
                    if(value!="on" && value!="off") throw std::runtime_error("--export-neural-evidence must be on or off");
                    exportNeuralEvidence=value=="on";
                }
                else if(option=="--neural-min-duration-ms") neuralCfg.minDurationMs=std::stod(value);
                else if(option=="--stem-activity") {
                    if(value!="raw"&&value!="sustain") throw std::runtime_error("--stem-activity must be raw or sustain");
                    cfg.sustainNeuralEvents=(value=="sustain");
                }
                else if(option=="--stem-tail-ms") cfg.neuralTailMs=std::stod(value);
                else if(option=="--stem-release-ms") cfg.neuralReleaseMs=std::stod(value);
                else if(option=="--stem-hold-floor") cfg.neuralHoldFloor=std::stod(value);
                else if(option=="--fundamental-boost") cfg.fundamentalBoost=std::stod(value);
                else if(option=="--allow-pitches") allowedPitches=parseAllowedPitches(value);
                else if(option=="--separation") {
                    if(value!="fixed"&&value!="joint") throw std::runtime_error("--separation must be fixed or joint");
                    cfg.jointHarmonicSeparation=value=="joint";
                }
                else if(option=="--joint-residual-floor") cfg.jointResidualFloor=std::stod(value);
                else if(option=="--joint-temporal-ms") cfg.jointTemporalMs=std::stod(value);
                else if(option=="--reuse-activations") activationCsv=value;
                else throw std::runtime_error("Unknown option: "+option);
            }
        }
        if(!sitarExe.empty() && sitarTflite.empty())
            throw std::runtime_error("--sitar-model path/to/Sitar.tflite is required with --sitar-exe");
        if(sitarExe.empty() && !sitarTflite.empty())
            throw std::runtime_error("--sitar-exe path/to/DDSPNativeSitar.exe required with --sitar-model");
        if(detector!="spectral" && detector!="basicpitch")
            throw std::runtime_error("--detector must be spectral or basicpitch");
        if(!allowedPitches.empty() && detector!="basicpitch")
            throw std::runtime_error("--allow-pitches requires --detector basicpitch");
        if(detector=="basicpitch") {
            if(onnxModel.empty() && activationCsv.empty()) throw std::runtime_error("--model nmp.onnx or --reuse-activations file.csv required for Basic Pitch");
            if(!userFirstPitch) cfg.firstPitch=21;
            if(!userLastPitch) cfg.lastPitch=108;
        }
        fs::create_directories(output);
        auto input=demo?makeDemo():polyphony::loadWav(inputPath);
        if(demo) polyphony::saveFloatWav(output/"demo_polyphonic_input.wav",input);
        std::cout<<"Input: "<<input.frames()<<" frames, "<<input.sampleRate<<" Hz, "<<input.channels<<" channel(s)\n";
        const auto analysisStart=std::chrono::steady_clock::now();
        std::cout<<"Analyzing simultaneous pitches...\n";
        polyphony::Analysis analysis;
        std::vector<polyphony::BasicPitchEvent> neuralEvents;
        if(!activationCsv.empty()) {
            std::cout<<"Reusing prior Basic Pitch note masks from "<<activationCsv.string()<<" (no ONNX inference)\n";
            analysis=readSavedActivations(activationCsv,input,cfg);
        } else if(detector=="basicpitch") {
            std::cout<<"Running Basic Pitch ONNX model...\n";
            const auto activations=polyphony::inferBasicPitch(input,onnxModel);
            if(exportNeuralEvidence) {
                std::ofstream raw(output/"neural_evidence.csv");
                if(!raw) throw std::runtime_error("Cannot write raw neural evidence");
                raw<<"time_s,midi,note_activation,onset_activation\n"<<std::setprecision(10);
                for(size_t t=0;t<activations.frames;t++) for(int p=0;p<polyphony::kBasicPitchBins;p++) {
                    const auto index=t*polyphony::kBasicPitchBins+p;
                    raw<<activations.frameSeconds(t)<<','<<p+21<<','<<activations.notes[index]<<','<<activations.onsets[index]<<'\n';
                }
                if(!raw) throw std::runtime_error("Incomplete neural evidence write");
            }
            neuralCfg.minPitch=std::max(21,cfg.firstPitch);
            neuralCfg.maxPitch=std::min(108,cfg.lastPitch);
            neuralEvents=polyphony::decodeBasicPitch(activations,neuralCfg);
            if(!allowedPitches.empty()) {
                const auto originalCount=neuralEvents.size();
                std::erase_if(neuralEvents,[&](const auto& event) {
                    return !std::binary_search(allowedPitches.begin(),allowedPitches.end(),event.midiPitch);
                });
                std::cout<<"Diagnostic pitch selection: "<<neuralEvents.size()<<"/"<<originalCount
                         <<" neural events retained (do NOT use for full-song transcription)\n";
            }
            analysis=polyphony::projectBasicPitch(input,cfg,activations,neuralEvents);
            std::cout<<"Predicted "<<neuralEvents.size()<<" note events\n";
        } else {
            analysis=polyphony::analyze(input,cfg);
        }
        std::cout<<"Detected "<<analysis.tracks.size()<<" pitch tracks";
        for(const auto& t:analysis.tracks) std::cout<<" "<<pitchLabel(t.pitchIndex);
        const auto analysisEnd=std::chrono::steady_clock::now();
        std::cout<<"\nReconstructing using phase-preserving masks...\n";
        std::cout<<"Requested reconstruction workers: "<<reconstructionThreads
                 <<" (0=auto; hardware concurrency="<<std::thread::hardware_concurrency()<<")\n";
        const auto reconstructStart=std::chrono::steady_clock::now();
        const auto reconstruction=polyphony::reconstruct(input,analysis,reconstructionThreads);
        const auto reconstructEnd=std::chrono::steady_clock::now();
        std::cout<<"Reconstruction completed in "<<std::fixed<<std::setprecision(3)
                 <<std::chrono::duration<double>(reconstructEnd-reconstructStart).count()<<" seconds\n";
        polyphony::saveFloatWav(output/"reconstruction.wav",reconstruction.mixture);
        polyphony::saveFloatWav(output/"residual.wav",reconstruction.residual);
        for(size_t i=0;i<analysis.tracks.size();i++) {
            const auto file=output/("voice_"+pitchLabel(analysis.tracks[i].pitchIndex)+".wav");
            polyphony::saveFloatWav(file,reconstruction.stems[i]);
        }
        writeCsv(output,analysis);
        writeStemEnergyDiagnostics(output,analysis,reconstruction);
        writeJointDiagnostics(output,reconstruction);
        if(detector=="basicpitch" && activationCsv.empty()) {
            std::ofstream eventsFile(output/"note_events.csv");
            eventsFile<<"pitch_label,pitch_hz,start_s,end_s,duration_s,mean_activation\n"<<std::setprecision(10);
            for(const auto& event:neuralEvents)
                eventsFile<<pitchLabel(event.midiPitch)<<','<<polyphony::hzForPitch(event.midiPitch)<<','
                          <<event.startSeconds<<','<<event.endSeconds<<','
                          <<event.endSeconds-event.startSeconds<<','<<event.confidence<<'\n';
        }
        const auto exportEnd=std::chrono::steady_clock::now();
        {
            std::ofstream report(output/"reconstruction_metrics.txt");
            report<<std::setprecision(12)
                  <<"sample_rate="<<input.sampleRate<<"\nchannels="<<input.channels
                  <<"\nframes="<<input.frames()<<"\ntracked_pitches="<<analysis.tracks.size()
                  <<"\nreconstruction_snr_db="<<reconstruction.snrDb
                  <<"\nreconstruction_max_abs_error="<<reconstruction.maxAbsoluteError
                  <<"\nNOTE: Near-perfect reconstruction is guaranteed by masks+residual, not by accurate pitch recognition.\n";
        }


        if(!sitarExe.empty()) {
            auto quote=[](const std::string& value)->std::string {
                if(value.find('"')!=std::string::npos || value.find('\n')!=std::string::npos ||
                   value.find('\r')!=std::string::npos)
                    throw std::runtime_error("Unsafe quoting characters in path");
                return "\""+value+"\"";
            };
            if(!fs::is_regular_file(sitarExe))
                throw std::runtime_error("Native Sitar executable not found: "+sitarExe.string());
            if(!fs::is_regular_file(sitarTflite))
                throw std::runtime_error("Sitar.tflite not found: "+sitarTflite.string());
            const auto outputDir=fs::absolute(output);
            const auto sitarOutput=outputDir/"sitar_native";
            std::cout<<"Rendering independent pitch tracks through native DDSP Sitar...\n"<<std::flush;
#ifdef _WIN32

            auto quoteWide=[](const fs::path& p)->std::wstring {
                const auto s=fs::absolute(p).wstring();
                if(s.find(L'"')!=std::wstring::npos) throw std::runtime_error("Invalid quote in path");
                return L"\""+s+L"\"";
            };
            auto command=quoteWide(sitarExe)+
                 L" --stems-dir "+quoteWide(outputDir)+
                 L" --model "+quoteWide(sitarTflite)+
                 L" --output-dir "+quoteWide(sitarOutput)+
                 L" --residual-gain "+std::to_wstring(sitarResidualGain)+
                 L" --envelope-match "+std::to_wstring(sitarEnvelopeMatch);
            std::vector<wchar_t> mutableCommand(command.begin(),command.end());
            mutableCommand.push_back(L'\0');
            STARTUPINFOW startup{};
            startup.cb=sizeof(startup);
            PROCESS_INFORMATION process{};
            const auto application=fs::absolute(sitarExe).wstring();
            const BOOL started=CreateProcessW(application.c_str(),mutableCommand.data(),
                 nullptr,nullptr,FALSE,0,nullptr,nullptr,&startup,&process);
            if(!started) throw std::runtime_error("Could not start native DDSPNativeSitar.exe (Win32 error "+
                                                std::to_string(GetLastError())+")");
            WaitForSingleObject(process.hProcess,INFINITE);
            DWORD code=1;
            GetExitCodeProcess(process.hProcess,&code);
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
            if(code!=0) throw std::runtime_error("Native Sitar renderer failed (exit code "+std::to_string(code)+")");
#else
            const auto cmd=quote(fs::absolute(sitarExe).string())+
                " --stems-dir "+quote(outputDir.string())+
                " --model "+quote(fs::absolute(sitarTflite).string())+
                " --output-dir "+quote(sitarOutput.string())+
                " --residual-gain "+std::to_string(sitarResidualGain)+
                " --envelope-match "+std::to_string(sitarEnvelopeMatch);
            if(const auto code=std::system(cmd.c_str());code!=0)
                throw std::runtime_error("Native Sitar renderer failed (status "+std::to_string(code)+")");
#endif
        }
        std::cout<<"Analysis: "<<std::chrono::duration<double>(analysisEnd-analysisStart).count()
                 <<" sec; WAV/CSV export: "<<std::chrono::duration<double>(exportEnd-reconstructEnd).count()<<" sec\n";
        std::cout<<"Reconstruction SNR: "<<std::fixed<<std::setprecision(2)<<reconstruction.snrDb<<" dB\n"
                 <<"Max absolute reconstruction error: "<<std::scientific<<reconstruction.maxAbsoluteError<<"\n"
                 <<"Files: "<<output.string()<<"\n";
        return 0;
    } catch(const std::exception& ex) {
        std::cerr<<"ERROR: "<<ex.what()<<'\n';return 1;
    }
}