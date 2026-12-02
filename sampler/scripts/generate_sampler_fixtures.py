"""Generate synthetic WAV fixtures for the sampler contract tests."""
import argparse
import math
import struct
from pathlib import Path
from generate_test_bank import generate


## @brief Write wave.
# @param path Filesystem path.
# @param format_tag Format tag.
# @param bits Bits.
# @param frames Audio frame count.
# @param rate Sample rate or rate parameter.
def write_wave(path, format_tag, bits, frames=3840, rate=48000):
    channels = 2
    block = channels * bits // 8
    samples = [0.08 * math.sin(2 * math.pi * 440 * i / rate) for i in range(frames) for _ in range(channels)]
    if format_tag == 3:
        data = struct.pack('<' + 'f' * len(samples), *samples)
    else:
        data = b''.join(round(x * 8388607).to_bytes(3, 'little', signed=True) for x in samples)
    fmt = struct.pack('<HHIIHH', format_tag, channels, rate, rate * block, block, bits)
    path.write_bytes(b'RIFF' + struct.pack('<I', 36 + len(data)) + b'WAVEfmt ' + struct.pack('<I', len(fmt)) + fmt + b'data' + struct.pack('<I', len(data)) + data)


## @brief Execute the command-line entry point.
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    generate(a.out / 'examples' / 'demo_bank')
    assets = a.out / 'tests' / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    write_wave(assets / 'float32.wav', 3, 32)
    write_wave(assets / 'pcm24.wav', 1, 24)


if __name__ == '__main__':
    main()
