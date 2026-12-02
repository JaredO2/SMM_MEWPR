#include "polyphony/BasicPitch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>
#ifdef POLYPHONY_WITH_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace polyphony {
#ifdef POLYPHONY_WITH_ONNX
namespace {

/**
 * @brief Convert audio to mono at the Basic Pitch sample rate.
 * @param audio Input audio.
 * @return Result of resample Mono.
 */
std::vector<float> resampleMono(const Audio& audio) {
    if(audio.sampleRate<8000||audio.channels<1||audio.channels>2||audio.samples.empty())
        throw std::runtime_error("Basic Pitch: unsupported WAV input");
    const double ratio=static_cast<double>(audio.sampleRate)/kBasicPitchRate;
    const size_t count=static_cast<size_t>(std::ceil(audio.frames()/ratio));
    std::vector<float> mono(audio.frames(),0.0f);
    for(size_t t=0;t<audio.frames();t++) for(int ch=0;ch<audio.channels;ch++)
        mono[t]+=audio.samples[t*audio.channels+ch]/audio.channels;
    if(audio.sampleRate==kBasicPitchRate) return mono;
    const double cutoff=std::min(1.0,1.0/ratio)*0.95;
    const int radius=24;
    std::vector<float> dst(count);
    for(size_t i=0;i<count;i++) {
        const double pos=i*ratio;
        const auto center=static_cast<int64_t>(std::floor(pos));
        double sum=0.0, norm=0.0;
        for(int k=-radius;k<=radius;k++) {
            const auto src=center+k;
            if(src<0||static_cast<size_t>(src)>=mono.size()) continue;
            const double x=pos-static_cast<double>(src);
            if(std::abs(x)>radius) continue;
            const double sinc=std::abs(x)<1e-9?1.0:std::sin(std::numbers::pi*cutoff*x)/(std::numbers::pi*cutoff*x);
            const double w=0.5+0.5*std::cos(std::numbers::pi*x/radius);
            const double weight=cutoff*sinc*w;
            sum+=weight*mono[static_cast<size_t>(src)];
            norm+=weight;
        }
        dst[i]=static_cast<float>(norm==0?0:sum/norm);
    }
    return dst;
}
/**
 * @brief Append retained activation frames from an ONNX output tensor.
 * @param output Output destination or result container.
 * @param width Width.
 * @param dst Destination object or path.
 */
void appendOutput(const Ort::Value& output, size_t width, std::vector<float>& dst) {
    const auto shape=output.GetTensorTypeAndShapeInfo().GetShape();
    if(shape.size()!=3||shape[0]!=1||shape[2]!=static_cast<int64_t>(width)||shape[1]<=kBasicPitchOverlapFrames)
        throw std::runtime_error("Basic Pitch ONNX output shape differs from expected [1,T,88/264]");
    const auto* ptr=output.GetTensorData<float>();
    const auto totalFrames=static_cast<size_t>(shape[1]);
    const auto edge=kBasicPitchOverlapFrames/2;
    dst.insert(dst.end(),ptr+edge*width,ptr+(totalFrames-edge)*width);
}
}
#endif

/**
 * @brief Infer Basic Pitch.
 * @param input Input.
 * @param path Filesystem path.
 * @return Result of infer Basic Pitch.
 */
BasicPitchActivations inferBasicPitch(const Audio& input,const std::filesystem::path& path) {
#ifndef POLYPHONY_WITH_ONNX
    (void)input;(void)path;
    throw std::runtime_error("Basic Pitch ONNX support not compiled. Configure with -DPOLYPHONY_ENABLE_ONNX=ON and -DONNXRUNTIME_ROOT=<directory>");
#else
    if(!std::filesystem::exists(path)) throw std::runtime_error("Basic Pitch model not found: "+path.string());
    const auto samples=resampleMono(input);
    if(samples.empty()) throw std::runtime_error("Basic Pitch: empty input");
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"polyphony_basicpitch"};
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
    Ort::Session session{env,path.wstring().c_str(),options};
#else
    Ort::Session session{env,path.string().c_str(),options};
#endif
    Ort::MemoryInfo cpu=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    constexpr std::array<int64_t,3> inputShape={1,kBasicPitchInputSamples,1};
    constexpr const char* inputName[]={"serving_default_input_2:0"};
    constexpr const char* outputNames[]={"StatefulPartitionedCall:1","StatefulPartitionedCall:2","StatefulPartitionedCall:0"};
    constexpr size_t pad=kBasicPitchOverlapFrames*kBasicPitchHopSamples/2;
    const size_t paddedLength=samples.size()+pad;
    BasicPitchActivations output;
    for(size_t pos=0;pos<paddedLength;pos+=kBasicPitchWindowStep) {
        std::vector<float> window(kBasicPitchInputSamples,0.0f);
        for(size_t i=0;i<window.size();i++) {
            const size_t index=pos+i;
            if(index>=pad && index-pad<samples.size()) window[i]=samples[index-pad];
        }
        auto tensor=Ort::Value::CreateTensor<float>(cpu,window.data(),window.size(),inputShape.data(),inputShape.size());
        auto tensors=session.Run(Ort::RunOptions{nullptr},inputName,&tensor,1,outputNames,3);
        const auto retained=static_cast<size_t>(tensors[0].GetTensorTypeAndShapeInfo().GetShape().at(1))-kBasicPitchOverlapFrames;
        if(retained!=142 || (output.retainedFramesPerWindow && output.retainedFramesPerWindow!=retained))
            throw std::runtime_error("Unexpected Basic Pitch retained window frame count");
        output.retainedFramesPerWindow=retained;
        appendOutput(tensors[0],kBasicPitchBins,output.notes);
        appendOutput(tensors[1],kBasicPitchBins,output.onsets);
        appendOutput(tensors[2],kBasicPitchContourBins,output.contours);
    }
    output.frames=output.notes.size()/kBasicPitchBins;
    output.sourceDurationSeconds=static_cast<double>(input.frames())/input.sampleRate;
    while(output.frames && output.frameSeconds(output.frames-1)>=output.sourceDurationSeconds)
        --output.frames;
    if(!output.frames) throw std::runtime_error("Basic Pitch: no in-source frames");
    output.notes.resize(output.frames*kBasicPitchBins);
    output.onsets.resize(output.frames*kBasicPitchBins);
    output.contours.resize(output.frames*kBasicPitchContourBins);
    return output;
#endif
}
}
