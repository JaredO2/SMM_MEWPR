#include "m321/SampleBackend.hpp"
#include <cassert>
#include <iostream>
#include <filesystem>
#include <cmath>
namespace fs=std::filesystem;
/**
 * @brief Execute the command-line entry point.
 * @param argc Argc.
 * @param argv Command-line arguments.
 * @return Result of main.
 */
int main(int argc,char** argv){
 assert(argc==2);auto bank=fs::path(argv[1]);
 m321::SampleBackend b(bank/"zones.tsv","synthetic_reference");
 auto assets=fs::path(argv[1]).parent_path().parent_path()/"tests"/"assets";
 for(const char* filename:{"float32.wav","pcm24.wav"}) {
  auto wave=m321::load_wave(assets/filename);assert(wave.rate==48000&&wave.channels==2&&wave.frames()==3840);
  assert(std::abs(wave.pcm[400])<0.11f);
 }
 const auto cap=b.capabilities();assert(cap.min_midi==36&&cap.max_midi==96&&cap.polyphonic);
 m320::Performance p;p.id="m321a-polyphonic-fixture";p.sample_rate=48000;p.source_frames=96000;
 p.source_sha256=std::string(64,'a');p.plan_sha256=std::string(64,'b');
 p.events={{"e0",48,4800,24000,-30.0},{"e1",72,7200,30000,-35.0},{"e2",48,24000,60000,-32.0}};
 auto r=b.render({p,"synthetic_reference","default"});m320::validate_result(p,r);
 assert(r.backend_id=="m321.multisample");assert(r.asset_sha256.size()==64);
 assert(r.interleaved.size()==192000);
 for(int i=0;i<4800;++i)assert(r.interleaved[2*i]==0.0f);
 bool sounded=false;for(int i=4800;i<24000;++i)if(std::abs(r.interleaved[2*i])>1e-5f){sounded=true;break;}assert(sounded);
 for(int i=60000;i<96000;++i)assert(r.interleaved[2*i]==0.0f);
 auto later=b.render({p,"synthetic_reference","default"});assert(later.interleaved==r.interleaved);

 auto single=p;single.events={p.events[0]};auto solo=b.render({single,"synthetic_reference","default"});
 double sq=0;for(int i=4800;i<24000;++i)sq+=double(solo.interleaved[2*i])*solo.interleaved[2*i];
 double db=20*std::log10(std::sqrt(sq/(24000.-4800.)));assert(std::abs(db+30.)<0.0002);
 bool threw=false;try { b.render({p,"nonexistent_instrument","default"}); }catch(const std::exception&){threw=true;}assert(threw);
 auto q=p;q.events[0].midi=97;threw=false;try{ b.render({q,"synthetic_reference","default"});}catch(const std::exception&){threw=true;}assert(threw);
 q=p;q.events[0].midi=42;q.events[0].end_sample=58000;auto transposed=b.render({q,"synthetic_reference","default"});assert(transposed.interleaved.size()==r.interleaved.size());
 q=p;q.events[0].midi=48;q.events[0].end_sample=150000;auto cropped=b.render({q,"synthetic_reference","default"});m320::validate_result(q,cropped);
 std::cout<<"M321A C++ sampler contract passed; polyphony, onset, pitch map, native PCM, truncation, deterministic replay, strict rejection, provenance.\n";
}
