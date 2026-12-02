#pragma once

#include "m320/performance.hpp"
#include "m321/NaturalTail.hpp"
#include "m321/Headroom.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include "polyphony/PerformanceExport.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace m321 {
namespace fs = std::filesystem;
/**
 * @brief Check.
 * @param ok Ok.
 * @param what What.
 */
inline void check(bool ok, const std::string& what) {if (!ok) throw std::runtime_error("M3.21A: "+what);}
/**
 * @brief Handle u16.
 * @param p Path or input value.
 * @return Result of u16.
 */
inline std::uint16_t u16(const unsigned char* p){return std::uint16_t(p[0]|(unsigned(p[1])<<8));}
/**
 * @brief Handle u32.
 * @param p Path or input value.
 * @return Result of u32.
 */
inline std::uint32_t u32(const unsigned char* p){return std::uint32_t(p[0])|(std::uint32_t(p[1])<<8)|(std::uint32_t(p[2])<<16)|(std::uint32_t(p[3])<<24);}
struct Wave { int rate{}, channels{}; std::vector<float> pcm;
/**
 * @brief Return the audio frame count.
 * @return Result of frames.
 */
std::size_t frames() const {return pcm.size()/static_cast<std::size_t>(channels);} };
/**
 * @brief Load wave.
 * @param path Filesystem path.
 * @return Result of load wave.
 */
inline Wave load_wave(const fs::path& path) {
 auto bytes=polyphony::m320bridge::readBytes(path);
 check(bytes.size()>=44 && bytes.compare(0,4,"RIFF")==0 && bytes.compare(8,4,"WAVE")==0,"expected RIFF/WAVE: "+path.string());
 const auto* raw=reinterpret_cast<const unsigned char*>(bytes.data());
 std::size_t pos=12, dataStart=0, dataBytes=0; int fmt=0,channels=0,bits=0;std::uint32_t rate=0; bool haveFmt=false,haveData=false;
 while(pos+8<=bytes.size()) {
  std::uint32_t n=u32(raw+pos+4);std::size_t data=pos+8;
  check(n<=bytes.size()-data,"invalid WAV chunk size");
  std::string tag=bytes.substr(pos,4);
  if(tag=="fmt ") {
   check(n>=16,"short fmt chunk"); fmt=u16(raw+data);channels=u16(raw+data+2);rate=u32(raw+data+4);bits=u16(raw+data+14);
   check((fmt==1 && (bits==16||bits==24))||(fmt==3&&bits==32),"supported formats are PCM16/24 or float32 WAV only");
   check((channels==1||channels==2)&&rate>=8000&&rate<=384000,"unsupported sample channels/rate");
   check(u16(raw+data+12)==channels*(bits/8),"invalid block alignment");haveFmt=true;
  } else if(tag=="data") {dataStart=data;dataBytes=n;haveData=true;}
  pos=data+n+(n&1);
 }
 check(haveFmt&&haveData&&dataBytes>0,"missing WAV format/data");
 std::size_t step=static_cast<std::size_t>(channels)*bits/8;check(dataBytes%step==0,"incomplete WAV frames");
 Wave w;w.rate=static_cast<int>(rate);w.channels=channels;w.pcm.reserve(dataBytes/(bits/8));
 for(std::size_t i=dataStart;i<dataStart+dataBytes;i+=bits/8){
  double v=0;
  if(fmt==1&&bits==16) v=static_cast<std::int16_t>(u16(raw+i))/32768.0;
  else if(fmt==1&&bits==24){std::int32_t s=static_cast<std::int32_t>(raw[i]|(raw[i+1]<<8)|(raw[i+2]<<16));if(s&0x800000)s|=~0xffffff;v=s/8388608.0;}
  else {float f;std::uint32_t b=u32(raw+i);std::memcpy(&f,&b,4);v=f;}
  check(std::isfinite(v),"nonfinite sample");w.pcm.push_back(static_cast<float>(v));
 }
 return w;
}
struct Zone { int min_midi{},max_midi{},root_midi{},release_ms{};std::string file;std::int64_t loop_start=-1,loop_end=-1;Wave wave; };
/**
 * @brief Split tab.
 * @param s S.
 * @return Result of split tab.
 */
inline std::vector<std::string> split_tab(const std::string& s){std::stringstream ss(s);std::string cell;std::vector<std::string> v;while(std::getline(ss,cell,'\t'))v.push_back(cell);return v;}
/**
 * @brief Handle to int.
 * @param s S.
 * @return Result of to int.
 */
inline int to_int(const std::string& s){std::size_t p=0;int v=std::stoi(s,&p);check(p==s.size(),"noninteger manifest field");return v;}
/**
 * @brief Handle to long.
 * @param s S.
 * @return Result of to long.
 */
inline std::int64_t to_long(const std::string& s){if(s=="-") return -1;std::size_t p=0;auto v=std::stoll(s,&p);check(p==s.size(),"noninteger loop point");return v;}
class SampleBackend final : public m320::Backend {
 std::string instrument_,preset_,asset_hash_;std::vector<Zone> zones_;m320::Capabilities caps_{}; TailPolicy tail_{};
public:
 struct TailEvent { std::string id; int midi; std::int64_t onset, note_off; TailSchedule schedule; double gain; };
 /**
  * @brief Handle tail events.
  * @return Result of tail events.
  */
 const std::vector<TailEvent>& tail_events() const { return tail_events_; }
private:
 std::vector<TailEvent> tail_events_;
 /**
  * @brief Handle within.
  * @param p Path or input value.
  * @param root Project or workspace root directory.
  * @return Result of within.
  */
 static bool within(const fs::path& p,const fs::path& root){auto a=p.begin(),b=root.begin();for(;b!=root.end();++b,++a)if(a==p.end()||*a!=*b)return false;return true;}
 /**
  * @brief Handle value.
  * @param z Z.
  * @param x Input value or array.
  * @param ch Ch.
  * @return Result of value.
  */
 static double value(const Zone& z,double x,int ch){
  if(z.loop_start>=0 && x>=static_cast<double>(z.loop_end)){
    const auto span=double(z.loop_end-z.loop_start);x=double(z.loop_start)+std::fmod(x-double(z.loop_start),span);
  }
  check(x>=0 && x<z.wave.frames(),"sample exhausted: add a valid sustain loop or longer sample");
  auto i=static_cast<std::size_t>(x),j=std::min(i+1,z.wave.frames()-1);double t=x-i;
  int sourceCh=z.wave.channels==1?0:ch;
  return (1.-t)*z.wave.pcm[i*z.wave.channels+sourceCh]+t*z.wave.pcm[j*z.wave.channels+sourceCh];
 }
public:
 /**
  * @brief Initialize SampleBackend.
  * @param manifest Manifest.
  * @param instrument Instrument identifier or description.
  * @param preset Preset.
  * @param tail Tail.
  */
 SampleBackend(const fs::path& manifest,std::string instrument,std::string preset="default",TailPolicy tail={}):instrument_(std::move(instrument)),preset_(std::move(preset)),tail_(tail) {
  check(!instrument_.empty()&&!preset_.empty(),"empty instrument/preset");
  auto root=fs::weakly_canonical(manifest.parent_path());
  std::ifstream in(manifest);check(bool(in),"missing manifest");std::string row;std::getline(in,row);
  check(row=="min_midi\tmax_midi\troot_midi\twav\trelease_ms\tloop_start\tloop_end","invalid manifest header");
  polyphony::m320bridge::Sha256 digest;auto manifestHash=polyphony::m320bridge::sha256File(manifest);digest.update(manifestHash.data(),manifestHash.size());
  int covered[128]{};
  while(std::getline(in,row)) {
   if(row.empty()||row[0]=='#')continue;
   auto a=split_tab(row);check(a.size()==7,"invalid manifest row");Zone z;
   z.min_midi=to_int(a[0]);z.max_midi=to_int(a[1]);z.root_midi=to_int(a[2]);z.file=a[3];z.release_ms=to_int(a[4]);z.loop_start=to_long(a[5]);z.loop_end=to_long(a[6]);
   check(z.min_midi>=0&&z.max_midi<=127&&z.min_midi<=z.max_midi&&z.root_midi>=0&&z.root_midi<=127,"invalid pitch range");
   check(z.release_ms>=1&&z.release_ms<=30000,"invalid release_ms");
   fs::path relative(z.file);check(!relative.is_absolute()&&!relative.empty(),"WAV path must be relative");auto path=fs::weakly_canonical(root/relative);
   check(within(path,root),"sample path outside instrument directory");z.wave=load_wave(path);
   check((z.loop_start<0&&z.loop_end<0)||(z.loop_start>=0&&z.loop_end>z.loop_start+1&&std::uint64_t(z.loop_end)<=z.wave.frames()),"invalid sustain loop points");
   for(int p=z.min_midi;p<=z.max_midi;++p){check(!covered[p],"overlapping zone pitch ranges");covered[p]=1;}
   auto fileHash=polyphony::m320bridge::sha256File(path);digest.update(fileHash.data(),fileHash.size());zones_.push_back(std::move(z));
  }
  check(!zones_.empty(),"no sample zones");asset_hash_=digest.final();
  caps_.min_midi=127;caps_.max_midi=0;caps_.polyphonic=true;
  for(const auto& z:zones_){caps_.min_midi=std::min(caps_.min_midi,z.min_midi);caps_.max_midi=std::max(caps_.max_midi,z.max_midi);}
 }
 /**
  * @brief Handle capabilities.
  * @return Result of capabilities.
  */
 m320::Capabilities capabilities() const override{return caps_;}
 /**
  * @brief Render.
  * @param request Request.
  * @return Result of render.
  */
 m320::RenderResult render(const m320::RenderRequest& request) override {
  check(request.instrument_id==instrument_&&request.preset_id==preset_,"incorrect instrument or preset");m320::validate_request(request,caps_);
  tail_events_.clear();
  const auto& p=request.performance;check(p.source_frames<=std::numeric_limits<std::int32_t>::max(),"experimental renderer source duration exceeds limit");
  m320::RenderResult result;result.sample_rate=p.sample_rate;result.channels=2;result.interleaved.assign(static_cast<std::size_t>(p.source_frames)*2,0.f);
  result.backend_id="m321.multisample";result.backend_version="0.3-i332b2b-experimental";result.asset_sha256=asset_hash_;
  std::size_t done=0;
  auto last=std::chrono::steady_clock::now()-std::chrono::seconds(2);
  auto progress=[&](){++done;auto now=std::chrono::steady_clock::now();if(done==p.events.size()||now-last>=std::chrono::seconds(2)){std::cout<<"PROGRESS\t"<<done<<'\t'<<p.events.size()<<std::endl;last=now;}};
  std::cout<<"PROGRESS\t0\t"<<p.events.size()<<std::endl;
  for(const auto& e:p.events){
   const Zone* z=nullptr;for(const auto& candidate:zones_)if(e.midi>=candidate.min_midi&&e.midi<=candidate.max_midi){z=&candidate;break;}
   check(z!=nullptr,"unmapped MIDI pitch "+std::to_string(e.midi));
   const auto length=e.end_sample-e.start_sample;check(length>0,"empty note");
   auto usable=std::min<std::int64_t>(length,p.source_frames-e.start_sample);
   const double step=std::exp2((e.midi-z->root_midi)/12.0)*z->wave.rate/double(p.sample_rate);
   check(step>0&&std::isfinite(step),"invalid pitch rate");
   if(tail_.mode!=TailMode::legacy){
    check(z->loop_start<0,"natural-tail modes require nonlooping samples");
    const auto available=static_cast<std::int64_t>(std::ceil(double(z->wave.frames())/step));
    const auto schedule=schedule_tail(length,p.source_frames-e.start_sample,available,p.sample_rate,z->release_ms,tail_);

    const auto reference=std::min(usable,available);
    const auto attack=std::min<std::int64_t>(length/2,std::llround(.005*p.sample_rate));
    const auto release=std::min<std::int64_t>(length/2,std::llround(z->release_ms*.001*p.sample_rate));
    double power=0.;
    for(std::int64_t i=0;i<reference;++i){
     double fade=1.;if(attack>0&&i<attack)fade*=double(i+1)/attack;
     if(release>0&&i>=length-release)fade*=double(length-i)/release;
     for(int ch=0;ch<2;++ch){const double v=value(*z,std::min(step*double(i),std::nextafter(double(z->wave.frames()),0.0)),ch)*fade;power+=v*v;}
    }
    const double rms=std::sqrt(power/(double(reference)*2));check(rms>1e-12,"silent sample region for note "+e.id);
    const double gain=std::pow(10.,e.target_rms_dbfs/20.)/rms;check(std::isfinite(gain)&&gain<1e6,"invalid event gain");
    for(std::int64_t i=0;i<schedule.frames;++i){
     double fade=tail_envelope(schedule,i);if(attack>0&&i<attack)fade*=double(i+1)/attack;
     for(int ch=0;ch<2;++ch)result.interleaved[static_cast<std::size_t>((e.start_sample+i)*2+ch)]+=static_cast<float>(value(*z,std::min(step*double(i),std::nextafter(double(z->wave.frames()),0.0)),ch)*fade*gain);
    }
    tail_events_.push_back({e.id,e.midi,e.start_sample,e.end_sample,schedule,gain});
    progress();continue;
   }
   std::vector<double> note(static_cast<std::size_t>(usable)*2);double power=0.;
   std::int64_t attack=std::min<std::int64_t>(length/2,std::llround(.005*p.sample_rate));
   std::int64_t release=std::min<std::int64_t>(length/2,std::llround(z->release_ms*.001*p.sample_rate));

   for(std::int64_t i=0;i<usable;++i){
    double fade=1.;if(attack>0&&i<attack)fade*=double(i+1)/attack;
    if(release>0&&i>=length-release)fade*=double(length-i)/release;
    for(int ch=0;ch<2;++ch){double v=value(*z,step*double(i),ch)*fade;note[2*i+ch]=v;power+=v*v;}
   }
   double rms=std::sqrt(power/(double(usable)*2));check(rms>1e-12,"silent sample region for note "+e.id);
   double gain=std::pow(10.,e.target_rms_dbfs/20.)/rms;
   check(std::isfinite(gain)&&gain<1e6,"invalid event gain");
   for(std::int64_t i=0;i<usable;++i)for(int ch=0;ch<2;++ch)
    result.interleaved[static_cast<std::size_t>((e.start_sample+i)*2+ch)]+=static_cast<float>(note[2*i+ch]*gain);
   progress();
  }
  std::cout<<"STAGE\tHeadroom and strict validation"<<std::endl;
  const auto headroom=apply_headroom(result.interleaved);
  std::cout<<std::setprecision(17)<<"HEADROOM\t"<<headroom.peak<<'\t'<<headroom.gain<<std::endl;
  m320::validate_result(p,result);return result;
 }
};
}
