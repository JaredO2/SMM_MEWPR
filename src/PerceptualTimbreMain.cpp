

#include "polyphony/PerceptualTimbre.h"
#include "polyphony/SitarConditioning.h"
#include "polyphony/SitarDynamics.h"
#include "polyphony/Wav.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace fs=std::filesystem;
using namespace polyphony;
namespace {
struct Cli {
    fs::path dry,wet,output,events;
    PerceptualSettings options;
};
/**
 * @brief Handle help.
 * @return Result of help.
 */
std::string help() {
    return "polyphonic_timbre --dry-stems DIR --sitar-stems DIR --output-dir DIR "
           "--mode off|loudness|hybrid|enhanced "
           "[--max-boost-db 4] [--max-cut-db 2] [--mel-blend 0.35] "
           "[--fundamental-boost-db 2.5] [--presence-cut-db 2.5] "
           "[--gain-strength 0.85] [--events-csv PATH]\n";
}
/**
 * @brief Parse.
 * @param argc Argc.
 * @param argv Command-line arguments.
 * @return Result of parse.
 */
Cli parse(int argc,char** argv) {
    Cli result;
    for(int i=1;i<argc;i++) {
        const std::string key=argv[i];
        if(key=="--help" || key=="-h") {std::cout<<help();std::exit(0);}
        if(i+1==argc) throw std::invalid_argument("Missing value for "+key);
        const std::string val=argv[++i];
        if(key=="--dry-stems") result.dry=val;
        else if(key=="--sitar-stems") result.wet=val;
        else if(key=="--output-dir") result.output=val;
        else if(key=="--events-csv") result.events=val;
        else if(key=="--mode") result.options.mode=parsePerceptualMode(val);
        else if(key=="--max-boost-db") result.options.maximumBoostDb=std::stod(val);
        else if(key=="--max-cut-db") result.options.maximumCutDb=std::stod(val);
        else if(key=="--mel-blend") result.options.melBlend=std::stod(val);
        else if(key=="--fundamental-boost-db") result.options.fundamentalBoostDb=std::stod(val);
        else if(key=="--presence-cut-db") result.options.presenceCutDb=std::stod(val);
        else if(key=="--gain-strength") result.options.loudnessStrength=std::stod(val);
        else throw std::invalid_argument("Unknown option "+key);
    }
    if(result.dry.empty() || result.wet.empty() || result.output.empty())
        throw std::invalid_argument(help());
    validatePerceptualSettings(result.options);
    return result;
}
/**
 * @brief Load Events.
 * @param path Filesystem path.
 * @return Result of load Events.
 */
std::map<std::string,std::vector<SitarOnset>> loadEvents(const fs::path& path) {
    std::map<std::string,std::vector<SitarOnset>> byStem;
    if(path.empty()) return byStem;
    std::ifstream in(path);
    if(!in) throw std::runtime_error("Cannot read "+path.string());
    std::string line;
    std::getline(in,line);
    if(line.rfind("stem,onset_source,onset_s",0)!=0)
        throw std::runtime_error("Unrecognized note_synthesis_events.csv header");
    while(std::getline(in,line)) {
        std::istringstream s(line);
        std::string stem,source,seconds;
        if(!std::getline(s,stem,',') || !std::getline(s,source,',') ||
           !std::getline(s,seconds,',')) continue;
        const auto t=std::stod(seconds);
        if(std::isfinite(t) && t>=0) byStem[stem].push_back({
            static_cast<std::size_t>(std::llround(t*50)),source});
    }
    for(auto& [key,events]:byStem) {
        std::sort(events.begin(),events.end(),[](auto& a,auto& b){return a.frame<b.frame;});
        events.erase(std::unique(events.begin(),events.end(),[](auto& a,auto& b){return a.frame==b.frame;}),events.end());
    }
    return byStem;
}
/**
 * @brief Handle detect From Stem.
 * @param dry Dry.
 * @return Result of detect From Stem.
 */
std::vector<SitarOnset> detectFromStem(const Audio& dry) {
    const auto count=static_cast<std::size_t>(std::ceil(dry.frames()*50.0/dry.sampleRate));
    std::vector<double> rms(count,0.0);
    for(std::size_t f=0;f<count;f++) {
        const auto start=std::min(dry.frames(),f*static_cast<std::size_t>(dry.sampleRate)/50);
        const auto end=std::min(dry.frames(),(f+1)*static_cast<std::size_t>(dry.sampleRate)/50);
        double e=0;
        for(auto i=start*dry.channels;i<end*dry.channels;i++) e+=dry.samples[i]*dry.samples[i];
        rms[f]=end>start?std::sqrt(e/((end-start)*dry.channels)):0;
    }
    const auto activity=sitarActivity(rms,-45,120,20);
    return detectSitarOnsets(rms,activity,{},SitarRetriggerMode::Audio,20,140,3.5);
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
        auto cli=parse(argc,argv);
        if(!fs::is_directory(cli.dry) || !fs::is_directory(cli.wet))
            throw std::runtime_error("Dry and Sitar stems must be existing directories");
        if(cli.events.empty() && fs::is_regular_file(cli.wet/"note_synthesis_events.csv"))
            cli.events=cli.wet/"note_synthesis_events.csv";
        const auto references=loadEvents(cli.events);
        fs::create_directories(cli.output);
        std::vector<fs::path> paths;
        for(const auto& entry:fs::directory_iterator(cli.wet)) {
            const auto name=entry.path().filename().string();
            if(entry.is_regular_file() && name.starts_with("sitar_voice_") && entry.path().extension()==".wav")
                paths.push_back(entry.path());
        }
        std::sort(paths.begin(),paths.end());
        if(paths.empty()) throw std::runtime_error("No sitar_voice_*.wav tracks were found");
        Audio mix=loadWav(paths.front());
        std::fill(mix.samples.begin(),mix.samples.end(),0.0f);
        std::ofstream report(cli.output/"perceptual_events.csv");
        report<<"stem,onset_s,end_s,dry_k_db,wet_k_db,applied_gain_db,max_abs_mel_eq_db,eligible\n";
        for(const auto& p:paths) {
            const auto name=p.filename().string();
            const auto dryName="voice_"+name.substr(std::string("sitar_voice_").size());
            const auto dryPath=cli.dry/dryName;
            if(!fs::is_regular_file(dryPath)) throw std::runtime_error("Missing dry stem "+dryPath.string());
            const auto dry=loadWav(dryPath),wet=loadWav(p);
            if(dry.frames()!=mix.frames() || dry.channels!=mix.channels || dry.sampleRate!=mix.sampleRate ||
               wet.frames()!=mix.frames() || wet.channels!=mix.channels || wet.sampleRate!=mix.sampleRate)
                throw std::runtime_error("Mismatched stem sizes/rates/channels for "+name);
            const auto midi=midiFromStemFileName(dryName);
            const double pitchHz=440.0*std::pow(2.0,(midi-69)/12.0);
            auto found=references.find(dryName);
            const auto events=found!=references.end()?found->second:detectFromStem(dry);
            auto treated=processPerceptualTimbre(dry,wet,events,20.0,pitchHz,cli.options);
            for(const auto& e:treated.events) report<<name<<','<<e.onsetSeconds<<','<<e.endSeconds
                <<','<<e.dryWeightedDb<<','<<e.wetWeightedDb<<','<<e.appliedGainDb
                <<','<<e.strongestBandDb<<','<<e.eligible<<'\n';
            saveFloatWav(cli.output/name,treated.audio);
            for(std::size_t i=0;i<mix.samples.size();i++) mix.samples[i]+=treated.audio.samples[i];
            std::cout<<name<<": "<<treated.events.size()<<" calibrated events\n";
        }
        const double peak=std::accumulate(mix.samples.begin(),mix.samples.end(),0.0,
            [](double a,float x){return std::max(a,std::abs(static_cast<double>(x)));});
        const double scale=peak>0.98?0.98/peak:1;
        for(auto& x:mix.samples) x*=static_cast<float>(scale);
        saveFloatWav(cli.output/"sitar_mix.wav",mix);
        std::ofstream metrics(cli.output/"perceptual_metrics.txt");
        metrics<<"mode="<<perceptualModeName(cli.options.mode)<<"\nvoices="<<paths.size()
            <<"\npeak_before_safety="<<peak<<"\nmaster_scale="<<scale
            <<"\nmethod=approx_K_weighted_event_RMS_plus_Mel_EQ_not_LUFS\n";
        std::cout<<"Wrote "<<(cli.output/"sitar_mix.wav").string()<<'\n';
    }catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
