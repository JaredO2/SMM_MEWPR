#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace m321 {
enum class TailMode { legacy, minimum_ring, natural_decay };
struct TailPolicy { TailMode mode=TailMode::legacy; int minimum_ms=1200; };
struct TailSchedule { std::int64_t frames, fade_start, fade_frames, sample_frames; bool timeline_crop, sample_short; };
/**
 * @brief Handle schedule tail.
 * @param length Length.
 * @param room Room.
 * @param sample_frames Sample frames.
 * @param rate Rate.
 * @param release_ms Release ms (milliseconds).
 * @param policy Policy.
 * @return Result of schedule tail.
 */
inline TailSchedule schedule_tail(std::int64_t length, std::int64_t room, std::int64_t sample_frames, int rate, int release_ms, TailPolicy policy) {
 if(length<=0 || room<=0 || sample_frames<=0 || rate<=0 || release_ms<=0 || policy.minimum_ms<0 || policy.minimum_ms>10000 || policy.mode==TailMode::legacy) throw std::invalid_argument("invalid natural tail schedule");
 const auto release=std::max<std::int64_t>(1,std::llround(double(rate)*release_ms/1000.0));
 const auto floor=std::llround(rate*policy.minimum_ms/1000.0);
 const auto desired=policy.mode==TailMode::natural_decay?sample_frames:std::max<std::int64_t>(length,floor)+release;
 const auto frames=std::min({desired,room,sample_frames});

 const auto safety=std::min<std::int64_t>(frames,std::max<std::int64_t>(1,std::llround(rate*.010)));
 const auto fade_start=policy.mode==TailMode::natural_decay?frames-safety:std::min<std::int64_t>(std::max<std::int64_t>(length,floor),frames-safety);
 return {frames,fade_start,frames-fade_start,sample_frames,room<std::min(desired,sample_frames),sample_frames<desired};
}
/**
 * @brief Handle tail envelope.
 * @param s S.
 * @param i Index.
 * @return Result of tail envelope.
 */
inline double tail_envelope(const TailSchedule& s,std::int64_t i) {
 return i<s.fade_start?1.0:std::max(0.0,double(s.frames-1-i)/std::max<std::int64_t>(1,s.fade_frames-1));
}
}
