#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace polyphony {
struct Audio {
    uint32_t sampleRate = 0;
    uint16_t channels = 0;

    std::vector<float> samples;
    [[nodiscard]]
    /**
     * @brief Return the audio frame count.
     * @return Result of frames.
     */
    std::size_t frames() const { return channels ? samples.size() / channels : 0; }
};

/**
 * @brief Load Wav.
 * @param path Filesystem path.
 * @return Result of load Wav.
 */
Audio loadWav(const std::filesystem::path& path);
/**
 * @brief Save Float Wav.
 * @param path Filesystem path.
 * @param audio Input audio.
 */
void saveFloatWav(const std::filesystem::path& path, const Audio& audio);
}
