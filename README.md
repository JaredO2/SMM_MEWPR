# SMM_MEWPR

Replace one aligned instrument stem using polyphonic recognition, native sample synthesis, source-guided amplitude matching, and the unchanged accompaniment. The default recognition backend is MuScriptor Small CFG 1. Basic Pitch + CFP is an optional alternative.

This is a **source distribution**. Install the required model environments, native dependencies and licensed sample audio separately. No pretrained weights, sample WAVs, or executables are bundled. Keep the original instrument banks' relative sample paths intact.

## Build

From the project root, with CMake, Ninja and a C++20 compiler installed:

```powershell
cmake -S . -B cmake-build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-release --config Release
cmake -S sampler -B cmake-build-m321a -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-m321a --config Release
ctest --test-dir cmake-build-release --output-on-failure
ctest --test-dir cmake-build-m321a --output-on-failure
```

For Basic Pitch ONNX inference, configure the core build with `-DPOLYPHONY_ENABLE_ONNX=ON` and `-DONNXRUNTIME_ROOT=/path/to/onnxruntime`. Use Windows paths when building with MSVC. The existing target names are retained for compatibility.

## Analyze the original recording

Run the application entry point in WSL or Linux after installing the MER environment described in `BEGINNER_SETUP.txt` or `BEGINNER_SETUP.docx`. FFmpeg, NumPy, SoundFile, Essentia TensorFlow and the two model chains are required. Run one MER job at a time.

```bash
"$HOME/.venvs/polyphony-mer/bin/python" scripts/application.py doctor
"$HOME/.venvs/polyphony-mer/bin/python" scripts/application.py analyze audio_input/song.mp3 outputs/song_analysis
```

If the model files have not yet been installed, review their licenses and run `analyze` with `--download-models` to explicitly permit downloading. Use `--models` and `--mer-python` to override installation paths. Relative installation paths are interpreted from the project root; input/output paths are relative to the working directory. The output directory must be new. Defaults are in `config/application.json`.

The application decodes a single mono or stereo audio stream (WAV, FLAC, MP3, or another FFmpeg-supported format) to 44.1 kHz float WAV without level normalization or intentional trimming. It then evaluates DEAM and EmoMusic independently under the existing CPU-only, one-thread, 600-second, 4096 MiB RSS-monitoring policy. The limits are configurable in `config/application.json`; RSS monitoring is a recoverable-process guard, not a kernel-crash guarantee. The doctor checks dependency imports and model-file presence and reports SHA-256 fingerprints; it does not run inference or certify model authenticity.

`analysis.json` records the processing status, input and prepared-audio hashes, format, and original emotion coordinates. `emotion/summary.csv`, `emotion/time_series.csv`, and `emotion/metadata.json` retain classifier-specific predictions and model provenance. `mer.log` contains inference diagnostics. The existing basic MER SVG is retained; it is not yet the final replacement-movement visualization. The `prepare` command evaluates the original before resolving the supplied-stem, Demucs or solo route. The `select` and `reintegrate` commands prepare a confirmed target for recognition and combine its generated replacement with the unchanged accompaniment. See [stem workflow](docs/STEM_WORKFLOW.txt). Full automatic candidate rendering and transformed MER remain separate until the application replacement controller is integrated.

## Replace an instrument

In WSL, activate or configure the model environment. `MUSCRIPTOR_PYTHON` and `BP_PYTHON` may point to the corresponding Python interpreters. The default interpreter paths are `~/.venvs/i334c-muscriptor/bin/python` and `~/.venvs/i334b-basicpitch/bin/python`. Recognition requires NumPy, SciPy and SoundFile; MuScriptor requires its pinned v0.4.0 model and CUDA environment. See `scripts/instrument_replacement/ms_model.json` for the model fingerprint and license.

```bash
bash scripts/instrument_replacement/replace.sh selected.wav output \
  --renderer cmake-build-m321a/m321a_render.exe \
  --zones sample_banks/meta_piano_v02_v1/zones.tsv \
  --instrument-id meta_piano_v02_v1 --family piano \
  --accompaniment accompaniment.wav
```

Use `m321a_render` without `.exe` for a Linux build. Repeat `--accompaniment` for each unchanged stem. All inputs must have the same 44.1 kHz frame count. The output directory must not already exist. Without accompaniment, the command renders the isolated replacement. Select Basic Pitch + CFP with `--backend basicpitch-cfp --bp-exe PATH --bp-model PATH`. Run the command with `--help` for available options.

Automatic decay uses natural decay for characterized nonlooped instruments. Select `--tail-mode minimum_ring --minimum-ms N` or `--tail-mode damper_proxy` to override it where supported. Additional terminal fade attenuation is opt-in using `--confirmed-song-fade --song-reference original_mix.wav`; the selected stem and original mix must establish a progressive terminal fade. The +24 dB gain guard remains in force. Source files, note timing, and accompaniment are not modified.

The replacement WAV, recognition evidence, performance contract, rendering and gain reports, and optional technical/listening mixes are written to the selected output directory.

## Python interfaces

Add `scripts` to `PYTHONPATH` and import:

- `music_functions`: recognition, native rendering, aligned replacement, Demucs separation and independent valence/arousal evaluation.
- `workflow_functions`: bank preparation, intake, selection, level processing, guarded MER and advanced workflows. See [advanced workflows](docs/WORKFLOWS.md).

Optional DDSP synthesis uses `native_ddsp`, the installed DDSP-VST dependencies, and the operational scripts in `scripts`. DDSP models are not part of this distribution.

## Project layout

| Directory | Purpose |
| --- | --- |
| `src`, `include` | C++ recognition and performance contracts |
| `sampler` | Native sample synthesis |
| `scripts` | Stable Python and command-line interfaces |
| `config` | Classifier, instrument and workflow settings |
| `sample_banks`, `instrument_private_cache` | Zone maps and staged-bank provenance |
| `instrument_incoming` | Empty runtime source locations for handpan and steelpan; restore vendor SFZ, samples and licenses before use |
| `native_ddsp` | Optional DDSP synthesis |
| `tests`, `benchmarks` | Regression tests and reconstruction benchmark |
| `docs` | Technical documentation |

Input folders are supplied; output folders and downloaded-model folders are created as needed by the application or installation commands. Optional third-party dependency directories and other vendor extraction directories are created during installation. Historical launchers, research reports, checkpoint directories and embedded archives are not distributed. Existing research archives are needed only for reproducing historical studies, not for ordinary replacement.

## Instrument registry

Use `scripts/application.py instruments OUTPUT.json` to inspect installed native banks, `recognize SELECTION.json OUTPUT` to create a reusable performance, and `screen PERFORMANCE.json OUTPUT.json` to determine compatible instruments. `render-native` creates a diagnostic native render. See `docs/INSTRUMENT_REGISTRY.txt` for requirements, optional treatments and staging.
