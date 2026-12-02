#pragma once


#include <cstddef>
#include <cstdint>
#include <vector>

namespace polyphony {

class ContinuousNoiseOLA {
public:



    /**
     * @brief Initialize ContinuousNoiseOLA.
     * @param hopSamples Hop Samples.
     * @param sampleRate Sample rate in Hz.
     * @param seed Seed.
     */
    explicit ContinuousNoiseOLA(std::size_t hopSamples = 320,
                                unsigned sampleRate = 16000,
                                std::uint32_t seed = 42);

    /**
     * @brief Render.
     * @param frames Audio frame count.
     * @param controlSmoothMs Control Smooth Ms.
     * @return Result of render.
     */
    std::vector<float> render(const std::vector<std::vector<float>>& frames,
                              double controlSmoothMs = 40.0) const;

private:
    std::size_t hop_;
    unsigned sampleRate_;
    std::uint32_t seed_;
};

}
