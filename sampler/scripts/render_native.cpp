#include "m321/SampleBackend.hpp"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
namespace fs=std::filesystem;
/**
 * @brief Handle tabs.
 * @param s S.
 * @return Result of tabs.
 */
static std::vector<std::string> tabs(const std::string& s){return m321::split_tab(s);}
/**
 * @brief Handle put16.
 * @param out Output destination.
 * @param n Count or length.
 */
static void put16(std::ofstream& out,std::uint16_t n){char a[2]={char(n),char(n>>8)};out.write(a,2);}
/**
 * @brief Handle put32.
 * @param out Output destination.
 * @param n Count or length.
 */
static void put32(std::ofstream& out,std::uint32_t n){char a[4]={char(n),char(n>>8),char(n>>16),char(n>>24)};out.write(a,4);}
/**
 * @brief Write wav.
 * @param p Path or input value.
 * @param r R.
 */
static void write_wav(const fs::path& p,const m320::RenderResult& r){
 auto bytes=std::uint64_t(r.interleaved.size())*sizeof(float);
 m321::check(bytes<std::numeric_limits<std::uint32_t>::max()-40,"WAV exceeds RIFF 4GB limit");
 std::ofstream out(p,std::ios::binary);m321::check(bool(out),"cannot create WAV output");
 out.write("RIFF",4);put32(out,36+std::uint32_t(bytes));out.write("WAVEfmt ",8);put32(out,16);put16(out,3);put16(out,std::uint16_t(r.channels));
 put32(out,std::uint32_t(r.sample_rate));put32(out,std::uint32_t(r.sample_rate*r.channels*4));put16(out,std::uint16_t(r.channels*4));put16(out,32);
 out.write("data",4);put32(out,std::uint32_t(bytes));

 static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"requires IEEE754 float32");
 for(float x:r.interleaved){std::uint32_t u;std::memcpy(&u,&x,4);put32(out,u);}
 m321::check(bool(out),"WAV write failed");
}
/**
 * @brief Execute the command-line entry point.
 * @param argc Argc.
 * @param argv Command-line arguments.
 * @return Result of main.
 */
int main(int argc,char** argv){
 try{
  if(argc==2&&std::string(argv[1])=="--renderer-version"){std::cout<<"i332b2b-headroom-progress-v1\n";return 0;}
  m321::check(argc==6||argc==9,"usage: m321a_render ZONES.tsv JOB.tsv INSTRUMENT PRESET OUTPUT.wav [minimum_ring|natural_decay MINIMUM_MS DIAGNOSTICS.tsv]");
  std::ifstream in(argv[2]);m321::check(bool(in),"missing job TSV");
  std::string row;std::getline(in,row);auto h=tabs(row);m321::check(h.size()==5,"bad job header");
  m320::Performance p;p.id=h[0];p.sample_rate=m321::to_int(h[1]);p.source_frames=m321::to_long(h[2]);p.source_sha256=h[3];p.plan_sha256=h[4];
  while(std::getline(in,row)){
   if(row.empty()) continue;
   auto cells=tabs(row);m321::check(cells.size()==5,"malformed event row");
   m320::Event e{cells[0],m321::to_int(cells[1]),m321::to_long(cells[2]),m321::to_long(cells[3]),std::stod(cells[4])};p.events.push_back(e);
  }
  m321::TailPolicy policy;
  if(argc==9){std::string mode=argv[6];m321::check(mode=="minimum_ring"||mode=="natural_decay","unknown tail mode");policy.mode=mode=="minimum_ring"?m321::TailMode::minimum_ring:m321::TailMode::natural_decay;policy.minimum_ms=m321::to_int(argv[7]);m321::check(policy.minimum_ms>=0&&policy.minimum_ms<=10000,"invalid minimum ms");m321::check(!fs::exists(argv[8]),"diagnostic output exists");m321::check(fs::absolute(argv[8]).lexically_normal()!=fs::absolute(argv[5]).lexically_normal(),"diagnostic and audio paths must differ");}
  std::cout<<"STAGE\tLoading sample bank"<<std::endl;
  m321::SampleBackend sampler(argv[1],argv[3],argv[4],policy);auto result=sampler.render({p,argv[3],argv[4]});
  fs::path out(argv[5]);m321::check(!fs::exists(out),"output already exists (no overwrite)");std::cout<<"STAGE\tWriting float32 WAV"<<std::endl;write_wav(out,result);
  if(argc==9){std::cout<<"STAGE\tWriting note diagnostics"<<std::endl;std::ofstream d(argv[8]);m321::check(bool(d),"cannot write diagnostics");d<<"id\tmidi\tonset\tnote_off\tplayback_end\tfade_start\tsample_frames\ttimeline_crop\tsample_short\tgain\n";for(const auto& e:sampler.tail_events())d<<e.id<<'\t'<<e.midi<<'\t'<<e.onset<<'\t'<<e.note_off<<'\t'<<e.onset+e.schedule.frames<<'\t'<<e.onset+e.schedule.fade_start<<'\t'<<e.schedule.sample_frames<<'\t'<<e.schedule.timeline_crop<<'\t'<<e.schedule.sample_short<<'\t'<<e.gain<<'\n';m321::check(bool(d),"diagnostic write failed");}
  std::cout<<"RENDER_OK\t"<<p.events.size()<<"\t"<<result.sample_rate<<"\t"<<result.channels<<"\t"<<p.source_frames<<"\t"<<result.asset_sha256<<"\n";
  return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 2;}
}
