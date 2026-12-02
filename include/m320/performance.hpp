#pragma once
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include <unordered_set>
#include <span>
namespace m320 {
struct Event { std::string id; int midi; std::int64_t start_sample, end_sample; double target_rms_dbfs; };
struct Performance { std::string id, source_sha256, plan_sha256; int sample_rate; std::int64_t source_frames; std::vector<Event> events; };
/**
 * @brief Handle frequency.
 * @param midi Midi.
 * @return Result of frequency.
 */
inline double frequency(int midi) { return 440.0 * std::exp2((midi-69)/12.0); }
/**
 * @brief Validate.
 * @param p Path or input value.
 */
inline void validate(const Performance& p) {
 if(p.id.empty() || p.sample_rate<=0 || p.source_frames<=0) throw std::invalid_argument("invalid performance clock/id");
 std::unordered_set<std::string> ids;
 for(const auto& e:p.events) if(e.id.empty() || !ids.insert(e.id).second || e.midi<0 || e.midi>127 || e.start_sample<0 || e.end_sample<=e.start_sample || e.start_sample>=p.source_frames || !std::isfinite(e.target_rms_dbfs)) throw std::invalid_argument("invalid event");
}
struct Capabilities { int min_midi=0,max_midi=127; bool polyphonic=true; };
struct RenderRequest { const Performance& performance; std::string instrument_id; std::string preset_id; };
struct RenderResult { int sample_rate; int channels; std::vector<float> interleaved; std::string backend_id, backend_version, asset_sha256; };
class Backend { public:
/**
 * @brief Release Backend resources.
 */
virtual ~Backend()=default;
/**
 * @brief Handle capabilities.
 * @return Result of capabilities.
 */
virtual Capabilities capabilities() const=0;
/**
 * @brief Render.
 * @return Result of render.
 */
virtual RenderResult render(const RenderRequest&)=0; };
/**
 * @brief Validate request.
 * @param r R.
 * @param c C.
 */
inline void validate_request(const RenderRequest& r,Capabilities c) {
 validate(r.performance); if(r.instrument_id.empty()) throw std::invalid_argument("missing instrument id");
 for(const auto& e:r.performance.events) if(e.midi<c.min_midi || e.midi>c.max_midi) throw std::invalid_argument("unsupported pitch");
 if(!c.polyphonic) for(std::size_t i=0;i<r.performance.events.size();++i) for(std::size_t j=i+1;j<r.performance.events.size();++j) {const auto& a=r.performance.events[i];const auto& b=r.performance.events[j];if(a.start_sample<b.end_sample && b.start_sample<a.end_sample) throw std::invalid_argument("polyphony unsupported");}
}
/**
 * @brief Validate result.
 * @param p Path or input value.
 * @param r R.
 */
inline void validate_result(const Performance& p,const RenderResult& r) {
 if(r.sample_rate!=p.sample_rate || (r.channels!=1 && r.channels!=2) || r.interleaved.size()/static_cast<std::size_t>(r.channels)!=static_cast<std::size_t>(p.source_frames) || r.interleaved.size()%r.channels || r.backend_id.empty() || r.backend_version.empty()) throw std::invalid_argument("render format/identity mismatch");
 for(auto x:r.interleaved) if(!std::isfinite(x) || std::abs(x)>1.f) throw std::invalid_argument("invalid audio amplitude");
}
}
