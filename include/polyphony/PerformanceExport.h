#pragma once



#include "m320/performance.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <locale>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace polyphony::m320bridge {
namespace fs = std::filesystem;

/**
 * @brief Require.
 * @param cond Cond.
 * @param message Message.
 */
inline void require(bool cond,const std::string& message) {
    if(!cond) throw std::runtime_error("M3.20B: "+message);
}
/**
 * @brief Read Bytes.
 * @param file File.
 * @return Result of read Bytes.
 */
inline std::string readBytes(const fs::path& file) {
    std::ifstream in(file,std::ios::binary);
    require(bool(in),"cannot open file: "+file.string());
    std::ostringstream out; out<<in.rdbuf();
    require(!in.bad(),"error reading: "+file.string());
    return out.str();
}

class Sha256 {
    static constexpr std::array<std::uint32_t,64> k_={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    std::array<std::uint32_t,8> h_={
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    std::array<std::uint8_t,64> block_{};
    std::size_t fill_=0;
    std::uint64_t length_=0;
    /**
     * @brief Handle rotr.
     * @param x Input value or array.
     * @param n Count or length.
     * @return Result of rotr.
     */
    static std::uint32_t rotr(std::uint32_t x,unsigned n){return (x>>n)|(x<<(32-n));}
    /**
     * @brief Handle compress.
     * @param p Path or input value.
     */
    void compress(const std::uint8_t* p) {
        std::uint32_t w[64]{};
        for(int i=0;i<16;++i) w[i]=(std::uint32_t(p[i*4])<<24)|(std::uint32_t(p[i*4+1])<<16)|
                                      (std::uint32_t(p[i*4+2])<<8)|p[i*4+3];
        for(int i=16;i<64;++i) {
            const auto a=w[i-15],b=w[i-2];
            const auto s0=rotr(a,7)^rotr(a,18)^(a>>3),s1=rotr(b,17)^rotr(b,19)^(b>>10);
            w[i]=w[i-16]+s0+w[i-7]+s1;
        }
        auto a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],h=h_[7];
        for(int i=0;i<64;++i){
            const auto s1=rotr(e,6)^rotr(e,11)^rotr(e,25);
            const auto t1=h+s1+((e&f)^(~e&g))+k_[i]+w[i];
            const auto s0=rotr(a,2)^rotr(a,13)^rotr(a,22);
            const auto t2=s0+((a&b)^(a&c)^(b&c));
            h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
        }
        h_[0]+=a;h_[1]+=b;h_[2]+=c;h_[3]+=d;h_[4]+=e;h_[5]+=f;h_[6]+=g;h_[7]+=h;
    }
public:
    /**
     * @brief Update.
     * @param ptr Ptr.
     * @param n Count or length.
     */
    void update(const void* ptr,std::size_t n) {
        const auto* p=static_cast<const std::uint8_t*>(ptr);
        require(n<=std::numeric_limits<std::uint64_t>::max()/8 &&
                length_<=std::numeric_limits<std::uint64_t>::max()-static_cast<std::uint64_t>(n)*8,
                "SHA-256 length overflow");
        length_+=static_cast<std::uint64_t>(n)*8;
        while(n){
            const auto count=std::min(n,64-fill_);
            std::memcpy(block_.data()+fill_,p,count);fill_+=count;p+=count;n-=count;
            if(fill_==64){compress(block_.data());fill_=0;}
        }
    }
    /**
     * @brief Handle final.
     * @return Result of final.
     */
    std::string final() {
        const auto bits=length_;
        const std::uint8_t one=0x80,zero=0;
        update(&one,1);
        while(fill_!=56) update(&zero,1);
        std::uint8_t len[8];
        for(int i=0;i<8;++i)len[i]=static_cast<std::uint8_t>(bits>>(56-8*i));
        update(len,8);
        std::ostringstream out;out<<std::hex<<std::setfill('0');
        for(auto n:h_)out<<std::setw(8)<<n;
        return out.str();
    }
};
/**
 * @brief Compute the SHA-256 fingerprint.
 * @param s S.
 * @return Result of sha256.
 */
inline std::string sha256(std::string_view s) {
    Sha256 h;h.update(s.data(),s.size());return h.final();
}
/**
 * @brief Handle sha256 File.
 * @param file File.
 * @return Result of sha256 File.
 */
inline std::string sha256File(const fs::path& file) {
    std::ifstream in(file,std::ios::binary);
    require(bool(in),"cannot open SHA-256 input: "+file.string());
    Sha256 h;std::array<char,65536> b{};
    while(in){in.read(b.data(),b.size());const auto n=in.gcount();if(n>0)h.update(b.data(),static_cast<std::size_t>(n));}
    require(!in.bad(),"SHA-256 input read failure: "+file.string());
    return h.final();
}
/**
 * @brief Handle quote.
 * @param s S.
 * @return Result of quote.
 */
inline std::string quote(std::string_view s) {
    std::ostringstream o;o<<'"';
    for(unsigned char c:s) {
        switch(c) {
          case '"':o<<"\\\"";break;
          case '\\':o<<"\\\\";break;
          case '\n':o<<"\\n";break;
          case '\r':o<<"\\r";break;
          case '\t':o<<"\\t";break;
          default: if(c<0x20) {o<<"\\u00"<<std::hex<<std::setfill('0')<<std::setw(2)<<int(c)<<std::dec;}
                   else o<<char(c);
        }
    }
    o<<'"';return o.str();
}
/**
 * @brief Parse Csv.
 * @param bytes Bytes.
 * @return Result of parse Csv.
 */
inline std::vector<std::vector<std::string>> parseCsv(const std::string& bytes) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> row;std::string field;
    std::size_t i=0;

    if(bytes.size()>=3 && (unsigned char)bytes[0]==0xef && (unsigned char)bytes[1]==0xbb &&
       (unsigned char)bytes[2]==0xbf)i=3;
    bool quoted=false,doneQuote=false,atStart=true;
    auto emitField=[&](){row.push_back(std::move(field));field.clear();atStart=true;doneQuote=false;};
    auto emitRow=[&](){emitField();rows.push_back(std::move(row));row.clear();};
    for(;i<bytes.size();++i) {
        const char c=bytes[i];
        if(quoted){
            if(c=='"'){
                if(i+1<bytes.size() && bytes[i+1]=='"'){field+='"';++i;}
                else {quoted=false;doneQuote=true;}
            } else field+=c;
        } else if(c==',' )emitField();
        else if(c=='\n' || c=='\r') {
            emitRow();if(c=='\r' && i+1<bytes.size() && bytes[i+1]=='\n')++i;
        } else if(c=='"' && atStart) {quoted=true;atStart=false;}
        else {require(!doneQuote && c!='"',"invalid CSV quoting");field+=c;atStart=false;}
    }
    require(!quoted,"unterminated quoted CSV field");
    if(!field.empty() || !row.empty() || doneQuote)emitRow();
    return rows;
}
/**
 * @brief Handle midi From Stem.
 * @param stem Stem.
 * @return Result of midi From Stem.
 */
inline int midiFromStem(const std::string& stem) {
    require(stem.rfind("voice_",0)==0 && stem.size()>10 && stem.ends_with(".wav"),"invalid voice filename: "+stem);
    const auto pitch=stem.substr(6,stem.size()-10);
    require(!pitch.empty(),"invalid note stem: "+stem);
    static const std::map<std::string,int> names={{"C",0},{"Cs",1},{"D",2},{"Ds",3},{"E",4},
        {"F",5},{"Fs",6},{"G",7},{"Gs",8},{"A",9},{"As",10},{"B",11}};
    const auto sep=pitch.find_first_of("-0123456789");
    require(sep!=std::string::npos,"missing octave: "+stem);
    const auto it=names.find(pitch.substr(0,sep));require(it!=names.end(),"invalid pitch name: "+stem);
    const auto oct=pitch.substr(sep);int octave=0;
    const auto result=std::from_chars(oct.data(),oct.data()+oct.size(),octave);
    require(result.ec==std::errc()&&result.ptr==oct.data()+oct.size(),"invalid octave: "+stem);
    const auto midi=12*(octave+1)+it->second;
    require(midi>=0&&midi<=127,"pitch outside 0..127: "+stem);
    return midi;
}
/**
 * @brief Handle positive Frame.
 * @param value Value to process.
 * @return Result of positive Frame.
 */
inline std::int64_t positiveFrame(const std::string& value) {
    std::int64_t n=0;
    const auto result=std::from_chars(value.data(),value.data()+value.size(),n);
    require(result.ec==std::errc() && result.ptr==value.data()+value.size() && n>=0,"invalid frame index: "+value);
    return n;
}
/**
 * @brief Handle finite Double.
 * @param value Value to process.
 * @return Result of finite Double.
 */
inline double finiteDouble(const std::string& value) {
    require(!value.empty(),"empty numeric field");
    std::size_t consumed=0;double n=0;
    try{n=std::stod(value,&consumed);}catch(...){throw std::runtime_error("M3.20B: invalid floating point value");}
    require(consumed==value.size() && std::isfinite(n),"invalid/nonfinite floating point value");
    return n;
}
/**
 * @brief Handle number.
 * @param x Input value or array.
 * @return Result of number.
 */
inline std::string number(double x) {
    require(std::isfinite(x),"invalid number");
    std::ostringstream s;s.imbue(std::locale::classic());s<<std::setprecision(17)<<x;return s.str();
}
struct LegacyRow {
    std::string stem,start_frame,end_frame,target_rms_db;
};
struct Imported {
    m320::Performance performance;
    std::vector<LegacyRow> rows;
    std::int64_t legacy_frame_samples=0;
    std::string source_sha256,plan_sha256;
    std::string source_metadata_sha256;
    std::size_t truncated_tails=0;
};
/**
 * @brief Import Plan.
 * @param plan Plan.
 * @param source Source input.
 * @param id Id.
 * @param sampleRate Sample rate in Hz.
 * @param sourceFrames Source Frames.
 * @param frameSeconds Frame Seconds.
 * @param metadata Metadata.
 * @return Result of import Plan.
 */
inline Imported importPlan(const fs::path& plan,const fs::path& source,
                            const std::string& id,int sampleRate,std::int64_t sourceFrames,
                            double frameSeconds=0.02,const fs::path& metadata={}) {
    require(!id.empty() && sourceFrames>0 && sampleRate>0,"empty performance id or invalid source clock");
    require(std::isfinite(frameSeconds) && frameSeconds>0,"invalid frame duration");
    const auto fsamples=frameSeconds*sampleRate;
    const auto rounded=std::round(fsamples);
    require(rounded>0 && rounded<=1e9 && std::abs(rounded-fsamples)<1e-7,
            "frame seconds not an integer sample count at source rate");
    const auto step=static_cast<std::int64_t>(rounded);
    const std::string bytes=readBytes(plan);
    const auto rows=parseCsv(bytes);
    require(!rows.empty() && rows.front()==std::vector<std::string>({"stem","start_frame","end_frame","target_rms_db"}),
            "unexpected legacy CSV header (requires exact stem,start_frame,end_frame,target_rms_db)");
    Imported result;
    result.plan_sha256=sha256(bytes);
    result.source_sha256=sha256File(source);
    if(!metadata.empty())result.source_metadata_sha256=sha256File(metadata);
    result.legacy_frame_samples=step;
    result.performance.id=id;
    result.performance.sample_rate=sampleRate;
    result.performance.source_frames=sourceFrames;
    result.performance.source_sha256=result.source_sha256;
    result.performance.plan_sha256=result.plan_sha256;
    for(std::size_t i=1;i<rows.size();++i){
        const auto& r=rows[i];require(r.size()==4,"invalid legacy row column count");
        const auto midi=midiFromStem(r[0]);
        const auto a=positiveFrame(r[1]);const auto b=positiveFrame(r[2]);
        require(b>a,"invalid event interval");
        require(b<=std::numeric_limits<std::int64_t>::max()/step,"event offset overflow");
        const auto start=a*step,end=b*step;
        require(start<sourceFrames,"event starts after source end");
        const auto db=finiteDouble(r[3]);
        std::ostringstream eventid;eventid<<'e'<<std::setw(6)<<std::setfill('0')<<i-1;
        result.performance.events.push_back({eventid.str(),midi,start,end,db});
        result.rows.push_back({r[0],r[1],r[2],r[3]});
        if(end>sourceFrames)++result.truncated_tails;
    }
    m320::validate(result.performance);
    return result;
}
/**
 * @brief Handle json.
 * @param d D.
 * @return Result of json.
 */
inline std::string json(const Imported& d) {
    const auto& p=d.performance;
    std::ostringstream o;o.imbue(std::locale::classic());
    o<<"{\n  \"schema\": \"music.performance/1\",\n  \"performance_id\": "<<quote(p.id)
     <<",\n  \"clock\": {\"sample_rate\": "<<p.sample_rate
     <<", \"source_frames\": "<<p.source_frames
     <<", \"legacy_frame_samples\": "<<d.legacy_frame_samples
     <<"},\n  \"pitch\": {\"reference_a4_hz\": 440.0, \"temperament\": \"12-TET\"},"
     <<"\n  \"dynamics\": {\"kind\": \"per_event_target_rms_dbfs\", \"continuous_controls\": null},"
     <<"\n  \"source\": {\"sha256\": "<<quote(d.source_sha256)<<"},"
     <<"\n  \"provenance\": {\"legacy_plan_sha256\": "<<quote(d.plan_sha256);
    if(!d.source_metadata_sha256.empty())
        o<<", \"legacy_meta_sha256\": "<<quote(d.source_metadata_sha256);
    o<<"},\n  \"events\": [\n";
    for(std::size_t i=0;i<p.events.size();++i){
        const auto& e=p.events[i];const auto& r=d.rows[i];
        o<<"    {\"id\": "<<quote(e.id)<<", \"midi\": "<<e.midi
         <<", \"start_sample\": "<<e.start_sample<<", \"end_sample\": "<<e.end_sample
         <<", \"target_rms_dbfs\": "<<number(e.target_rms_dbfs)
         <<", \"legacy\": {\"row_index\": "<<i<<", \"stem\": "<<quote(r.stem)
         <<", \"start_frame\": "<<quote(r.start_frame)<<", \"end_frame\": "<<quote(r.end_frame)
         <<", \"target_rms_db\": "<<quote(r.target_rms_db)<<"}}";
        if(i+1<p.events.size())o<<',';
        o<<'\n';
    }
    o<<"  ]\n}\n";
    return o.str();
}
/**
 * @brief Write New File.
 * @param output Output destination or result container.
 * @param bytes Bytes.
 */
inline void writeNewFile(const fs::path& output,std::string_view bytes) {
    require(!fs::exists(output),"refusing to overwrite existing output: "+output.string());
    require(output.has_parent_path() ? fs::is_directory(output.parent_path()) : true,
            "output parent does not exist: "+output.parent_path().string());
    std::ofstream out(output,std::ios::binary);
    require(bool(out),"cannot create output: "+output.string());
    out.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
    require(bool(out),"failed to write output: "+output.string());
}

struct ControlPoint {
    std::string event_id,parameter,unit;
    std::int64_t offset_samples=0;
    double value=0;
};
struct Controls {
    std::vector<ControlPoint> points;
    std::string control_csv_sha256;
};
/**
 * @brief Import Controls.
 * @param csv Csv.
 * @param perf Perf.
 * @return Result of import Controls.
 */
inline Controls importControls(const fs::path& csv,const Imported& perf) {
    const auto bytes=readBytes(csv);
    const auto rows=parseCsv(bytes);
    require(!rows.empty() && rows[0]==std::vector<std::string>({"event_id","parameter","offset_samples","value","unit"}),
            "control CSV header must be event_id,parameter,offset_samples,value,unit");
    Controls result;result.control_csv_sha256=sha256(bytes);
    std::unordered_map<std::string,std::int64_t> dur;
    for(const auto& e:perf.performance.events)dur[e.id]=e.end_sample-e.start_sample;
    std::map<std::pair<std::string,std::string>,std::int64_t> last;
    for(std::size_t i=1;i<rows.size();++i){
        const auto& r=rows[i];require(r.size()==5,"invalid control CSV row");
        const auto d=dur.find(r[0]);require(d!=dur.end(),"unknown event_id in control file");
        require((r[1]=="amplitude_gain_db"&&r[4]=="dB") ||
                (r[1]=="pitch_deviation_cents"&&r[4]=="cents"),"unknown parameter/unit");
        const auto offset=positiveFrame(r[2]);
        require(offset<d->second,"control sample offset beyond event duration");
        const auto key=std::make_pair(r[0],r[1]);
        if(const auto it=last.find(key);it!=last.end())require(offset>it->second,"control points must increase strictly per event/parameter");
        last[key]=offset;
        result.points.push_back({r[0],r[1],r[4],offset,finiteDouble(r[3])});
    }
    require(!result.points.empty(),"control CSV contains no measurements");
    return result;
}
/**
 * @brief Handle controls Json.
 * @param c C.
 * @param perf Perf.
 * @param performanceJsonHash Performance Json Hash.
 * @return Result of controls Json.
 */
inline std::string controlsJson(const Controls& c,const Imported& perf,const std::string& performanceJsonHash) {
    std::ostringstream o;o.imbue(std::locale::classic());
    o<<"{\n  \"schema\": \"music.performance.controls/1\",\n  \"performance_id\": "<<quote(perf.performance.id)
     <<",\n  \"performance_sha256\": "<<quote(performanceJsonHash)
     <<",\n  \"control_csv_sha256\": "<<quote(c.control_csv_sha256)
     <<",\n  \"interpolation\": \"linear_between_supplied_points\",\n"
     <<"  \"boundary_policy\": \"undefined_outside_supplied_points\",\n"
     <<"  \"points\": [\n";
    for(std::size_t i=0;i<c.points.size();++i){
        const auto& p=c.points[i];
        o<<"    {\"event_id\": "<<quote(p.event_id)<<", \"parameter\": "<<quote(p.parameter)
         <<", \"offset_samples\": "<<p.offset_samples<<", \"value\": "<<number(p.value)
         <<", \"unit\": "<<quote(p.unit)<<"}";
        if(i+1<c.points.size())o<<',';
        o<<'\n';
    }
    o<<"  ]\n}\n";
    return o.str();
}

}
