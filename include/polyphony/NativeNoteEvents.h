#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace polyphony {
inline constexpr double nativeFrameSeconds = 0.02;
struct NativeNoteEvent {
    std::size_t startFrame{}, endFrame{};
    double targetRmsDb{};
};
using NativeNotePlan = std::map<std::string, std::vector<NativeNoteEvent>>;
/**
 * @brief Read Native Note Plan.
 * @param file File.
 * @return Result of read Native Note Plan.
 */
inline NativeNotePlan readNativeNotePlan(const std::filesystem::path& file) {
    std::ifstream input(file);
    std::string line;
    if(!std::getline(input,line)) throw std::runtime_error("Cannot read event plan: "+file.string());
    if(!line.empty() && line.back()=='\r') line.pop_back();
    if(line.starts_with("\xEF\xBB\xBF")) line.erase(0,3);
    if(line!="stem,start_frame,end_frame,target_rms_db")
        throw std::runtime_error("Invalid native note plan header");
    NativeNotePlan out;
    auto asFrame=[](const std::string& text) {
        if(text.empty() || text.find_first_not_of("0123456789")!=std::string::npos)
            throw std::runtime_error("Expected nonnegative integer event frame");
        const auto n=std::stoull(text);
        if(n>100000000ULL) throw std::runtime_error("Event frame exceeds safety limit");
        return static_cast<std::size_t>(n);
    };
    while(std::getline(input,line)) {
        if(!line.empty() && line.back()=='\r') line.pop_back();
        if(line.empty()) continue;
        std::istringstream row(line);
        std::string stem,a,b,d,extra;
        if(!std::getline(row,stem,',') || !std::getline(row,a,',') ||
           !std::getline(row,b,',') || !std::getline(row,d,',') || std::getline(row,extra,',') ||
           !stem.starts_with("voice_") || !stem.ends_with(".wav") ||
           stem.find_first_of("/\\")!=std::string::npos)
            throw std::runtime_error("Invalid event plan row: "+line);
        std::size_t used=0;
        const auto db=std::stod(d,&used);
        const NativeNoteEvent e{asFrame(a),asFrame(b),db};
        if(used!=d.size() || !std::isfinite(db) || db < -120 || db > 12 || e.startFrame>=e.endFrame)
            throw std::runtime_error("Invalid event time or loudness: "+line);
        auto& events=out[stem];
        if(!events.empty() && e.startFrame<events.back().endFrame)
            throw std::runtime_error("Overlapping/unsorted intended notes in "+stem);
        events.push_back(e);
    }
    if(out.empty()) throw std::runtime_error("Empty native event plan");
    return out;
}
/**
 * @brief Validate Native Note Frames.
 * @param events Note event sequence.
 * @param frames Audio frame count.
 */
inline void validateNativeNoteFrames(const std::vector<NativeNoteEvent>& events,std::size_t frames) {
    std::size_t prior=0;
    for(const auto& e:events) {
        if(e.startFrame<prior || e.startFrame>=e.endFrame || e.endFrame>frames ||
           !std::isfinite(e.targetRmsDb) || e.targetRmsDb < -120 || e.targetRmsDb > 12)
            throw std::runtime_error("Invalid or out-of-track native note interval");
        prior=e.endFrame;
    }
}
/**
 * @brief Handle native Tail Frames.
 * @param ms Ms.
 * @return Result of native Tail Frames.
 */
inline std::size_t nativeTailFrames(double ms) {
    if(!std::isfinite(ms) || ms<0 || ms>2000) throw std::invalid_argument("Invalid release tail");
    return static_cast<std::size_t>(std::ceil(ms/20.0));
}
/**
 * @brief Handle native Excitation Db.
 * @param e E.
 * @param localFrame Local Frame.
 * @param tailFrames Tail Frames.
 * @return Result of native Excitation Db.
 */
inline double nativeExcitationDb(const NativeNoteEvent& e,std::size_t localFrame,std::size_t tailFrames) {
    const auto body=e.endFrame-e.startFrame;
    if(localFrame<body || !tailFrames) return e.targetRmsDb;
    const double fraction=std::min(1.0,static_cast<double>(localFrame-body+1)/tailFrames);
    return e.targetRmsDb-36.0*fraction;
}
struct NativeGain {
    double appliedDb{};
    bool eligible{};
    bool limited{};
};
/**
 * @brief Handle native Note Gain.
 * @param targetDb Target Db.
 * @param renderedRms Rendered Rms.
 * @param limitDb Limit Db.
 * @return Result of native Note Gain.
 */
inline NativeGain nativeNoteGain(double targetDb,double renderedRms,double limitDb) {
    if(!std::isfinite(targetDb) || !std::isfinite(renderedRms) || renderedRms<0 ||
       !std::isfinite(limitDb) || limitDb<0 || limitDb>36)
        throw std::invalid_argument("Invalid native note gain inputs");
    if(renderedRms<=1e-6) return {};
    const double requested=targetDb-20*std::log10(renderedRms);
    const double applied=std::clamp(requested,-limitDb,limitDb);
    return {applied,true,std::abs(requested-applied)>1e-8};
}
}
