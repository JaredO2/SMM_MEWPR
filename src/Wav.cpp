#include "polyphony/Wav.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace polyphony {
namespace {
/**
 * @brief Handle u16.
 * @param p Path or input value.
 * @return Result of u16.
 */
uint16_t u16(const uint8_t* p) { return uint16_t(p[0]) | uint16_t(p[1]) << 8; }
/**
 * @brief Handle u32.
 * @param p Path or input value.
 * @return Result of u32.
 */
uint32_t u32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
/**
 * @brief Handle wr16.
 * @param s S.
 * @param n Count or length.
 */
void wr16(std::ostream& s, uint16_t n) { for (int i=0;i<2;i++) s.put(static_cast<char>((n>>(8*i))&255)); }
/**
 * @brief Handle wr32.
 * @param s S.
 * @param n Count or length.
 */
void wr32(std::ostream& s, uint32_t n) { for (int i=0;i<4;i++) s.put(static_cast<char>((n>>(8*i))&255)); }
/**
 * @brief Read Exact.
 * @param in In.
 * @param dst Destination object or path.
 * @param n Count or length.
 */
void readExact(std::istream& in, char* dst, std::streamsize n) {
    if (!in.read(dst, n)) throw std::runtime_error("Truncated WAV file");
}
}
/**
 * @brief Load Wav.
 * @param path Filesystem path.
 * @return Result of load Wav.
 */
Audio loadWav(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open input WAV: " + path.string());
    std::array<uint8_t,12> root{};
    readExact(in, reinterpret_cast<char*>(root.data()),12);
    if (std::memcmp(root.data(),"RIFF",4) != 0 || std::memcmp(root.data()+8,"WAVE",4) != 0)
        throw std::runtime_error("Only little-endian RIFF/WAVE is supported");
    uint16_t format=0, bits=0, channels=0, blockAlign=0;
    uint32_t sampleRate=0;
    std::vector<uint8_t> data;
    bool haveFmt=false, haveData=false;
    while (in && !(haveFmt && haveData)) {
        std::array<uint8_t,8> hdr{};
        if (!in.read(reinterpret_cast<char*>(hdr.data()),8)) break;
        const auto len=u32(hdr.data()+4);
        if (std::memcmp(hdr.data(),"fmt ",4)==0) {
            if (len < 16 || len>65536) throw std::runtime_error("Invalid WAV fmt chunk");
            std::vector<uint8_t> buf(len);
            readExact(in, reinterpret_cast<char*>(buf.data()),static_cast<std::streamsize>(len));
            format=u16(buf.data()); channels=u16(buf.data()+2); sampleRate=u32(buf.data()+4);
            blockAlign=u16(buf.data()+12); bits=u16(buf.data()+14);
            if(format==0xFFFE && len>=40) format=u16(buf.data()+24);
            haveFmt=true;
        } else if (std::memcmp(hdr.data(),"data",4)==0) {
            if(len > 1024u*1024u*1024u) throw std::runtime_error("WAV data > 1 GiB not supported in prototype");
            data.resize(len);
            readExact(in,reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(len));
            haveData=true;
        } else {
            in.seekg(static_cast<std::streamoff>(len),std::ios::cur);
        }
        if(len&1u) in.seekg(1,std::ios::cur);
    }
    if(!haveFmt||!haveData) throw std::runtime_error("WAV missing fmt or data chunk");
    if(channels<1||channels>2||sampleRate<8000||sampleRate>192000)
        throw std::runtime_error("This milestone supports mono/stereo WAV at 8-192 kHz");
    if (!((format==1&&(bits==16||bits==24||bits==32))||(format==3&&bits==32)))
        throw std::runtime_error("Unsupported WAV encoding; convert to PCM 16/24/32 or float32 WAV");
    const auto bytesPerSample=bits/8;
    if(blockAlign!=channels*bytesPerSample || data.size()%blockAlign!=0)
        throw std::runtime_error("Malformed WAV block alignment");
    Audio result{sampleRate,channels,{}};
    result.samples.resize(data.size()/bytesPerSample);
    for(size_t i=0;i<result.samples.size();i++) {
        const uint8_t* p=data.data()+i*bytesPerSample;
        if(format==3) {
            const uint32_t raw=u32(p);
            float v;
            static_assert(sizeof(v)==sizeof(raw));
            std::memcpy(&v,&raw,sizeof(v));
            result.samples[i]=std::isfinite(v)?v:0.0f;
        } else if(bits==16) {
            result.samples[i]=static_cast<float>(static_cast<int16_t>(u16(p)))/32768.0f;
        } else if(bits==24) {
            int32_t v=static_cast<int32_t>(uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16));
            if(v & 0x800000) v |= ~0xFFFFFF;
            result.samples[i]=static_cast<float>(v)/8388608.0f;
        } else {
            const int32_t v=static_cast<int32_t>(u32(p));
            result.samples[i]=static_cast<float>(static_cast<double>(v)/2147483648.0);
        }
    }
    return result;
}
/**
 * @brief Save Float Wav.
 * @param path Filesystem path.
 * @param audio Input audio.
 */
void saveFloatWav(const std::filesystem::path& path, const Audio& audio) {
    if(!audio.sampleRate||!audio.channels||audio.samples.size()%audio.channels)
        throw std::runtime_error("Invalid Audio for WAV writing");
    const uint64_t bytes=audio.samples.size()*sizeof(float);
    if(bytes>std::numeric_limits<uint32_t>::max()-36) throw std::runtime_error("WAV exceeds RIFF size limit");
    std::ofstream out(path,std::ios::binary);
    if(!out) throw std::runtime_error("Cannot create output WAV: " + path.string());
    out.write("RIFF",4); wr32(out,static_cast<uint32_t>(36+bytes)); out.write("WAVE",4);
    out.write("fmt ",4); wr32(out,16); wr16(out,3); wr16(out,audio.channels);
    wr32(out,audio.sampleRate); wr32(out,audio.sampleRate*audio.channels*4);
    wr16(out,static_cast<uint16_t>(audio.channels*4)); wr16(out,32);
    out.write("data",4); wr32(out,static_cast<uint32_t>(bytes));
    for(float v:audio.samples) {
        uint32_t bits=0; std::memcpy(&bits,&v,sizeof(bits)); wr32(out,bits);
    }
    if(!out) throw std::runtime_error("Failed writing WAV");
}
}
