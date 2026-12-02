# Basic Pitch neural detector (Milestone 2)

This milestone adds a **C++ ONNX Runtime adapter** for Spotify Basic Pitch to the
Milestone 1 spectral recognizer. The model is external: **no neural weights and
no ONNX Runtime binaries are bundled**. The project's normal (spectral) CMake
build remains dependency-free.

## Prepare Windows dependencies (CLion + MSVC 2026)

1. Obtain the official **x64 Windows ONNX Runtime CPU** release archive from:
   https://github.com/microsoft/onnxruntime/releases
   Extract it so that `third_party/onnxruntime-win-x64-<version>/include` and
   `/lib/onnxruntime.lib`, `/lib/onnxruntime.dll` exist.
2. Obtain **`nmp.onnx`** from the official Spotify Basic Pitch package or repo:
   https://github.com/spotify/basic-pitch
   The package stores it under
   `basic_pitch/saved_models/icassp_2022/nmp.onnx`.
   You can install the official Python package in a separate Python 3.10
   virtual environment and locate the file, without using Python at runtime:

   ```powershell
   py -3.10 -m venv .venv-model
   .\.venv-model\Scripts\python.exe -m pip install "basic-pitch[onnx]"
   .\.venv-model\Scripts\python.exe -c "import basic_pitch, pathlib; print(pathlib.Path(basic_pitch.__file__).parent / 'saved_models' / 'icassp_2022' / 'nmp.onnx')"
   ```

   If the path shown does not exist, check the installed package version or
   retrieve the ONNX model from the official repo. You do not need to install
   TensorFlow into CLion or copy the model inside the source tree.

3. In **CLion → Settings → Build, Execution, Deployment → CMake**, add the
   following *CMake options* to the Release profile (adapt the actual directory):

   ```text
   -DPOLYPHONY_ENABLE_ONNX=ON -DONNXRUNTIME_ROOT=third_party/onnxruntime-win-x64-1.26.0
   ```

   Use the extracted ONNX Runtime directory that actually exists. ONNX Runtime's
   DLL is copied beside `polyphonic_demo.exe` by CMake's post-build command.
   Do not pass `-D` variables as *Build options* or after `cmake --build`.

4. Build `polyphonic_demo`. If you don't yet have ONNX Runtime, leave
   `POLYPHONY_ENABLE_ONNX` off and build/run both tests and the spectral demo.

## Inference

Export 5–20 seconds of **isolated piano chords** from REAPER, preferably as a
44.1 kHz or 48 kHz 32-bit float WAV. Run this in your working directory:

```powershell
.\cmake-build-release\polyphonic_demo.exe `
  "audio_input/piano_chords.wav" `
  ".\basic_pitch_results" `
  --detector basicpitch `
  --model "models/basic_pitch/nmp.onnx" `
  --onset-threshold 0.5 `
  --frame-threshold 0.3 `
  --max-stems 24
```

The executable now selects either `--detector spectral` (the Milestone 1
algorithm, default) or `--detector basicpitch`. Neural mode automatically
covers MIDI pitches 21 through 108, unless you supply `--first-pitch` and/or
`--last-pitch`. `--max-stems` caps the number of different pitch-index WAV files,
not the number of simultaneous or repeated note events. Event predictions may
include pitches that are omitted from the stem files when the cap is reached.

Compare the outputs:

- `note_events.csv` — predicted pitch, beginning, ending and note confidence
  (the confidence is a **network activation**, not an acoustic loudness estimate).
- `pitch_activations.csv` — model note activations projected onto the original
  audio's STFT time grid.
- `voice_<note>.wav` — the original audio associated with a pitch by a harmonic
  mask. It is not a perfectly separated original note or a newly synthesized
  instrument.
- `residual.wav` — unassigned original audio.
- `reconstruction.wav` — sum of the pitch-assigned streams and residual.
- `reconstruction_metrics.txt` — reconstruction error of the mixture.

**No MIDI file is generated or required**. Internally pitch bins use MIDI note
numbers as a convenient frequency index, not as a MIDI sequencer or sound source.

## Implementation status and limitations

- C++20 `BasicPitchOrt.cpp`: reads WAV data, downmixes stereo, resamples to
  22,050 Hz, pads with 3,840 leading zeros, processes 43,844-sample overlapping
  windows with a 36,164-sample step, runs ONNX, trims 15 prediction frames at
  each edge, and concatenates outputs.
- The ONNX graph's input/output names are taken from Spotify's public Basic
  Pitch implementation (`serving_default_input_2:0`, and
  `StatefulPartitionedCall:1`, `:2`, `:0`). Model signatures may change in
  alternative releases; a mismatch is reported as an inference error.
- The decoder is **a simplified implementation**, not a line-for-line port of
  Spotify's onset inference, MELoDiA postprocessing, pitch-bend handling, or
  time alignment. The resampler also differs from librosa's. Expect onset/offset
  discrepancies until reference-parity tests are performed.
- The model predicts multiple simultaneous note activations but does **not**
  isolate same-pitch instruments, provide true per-note loudness envelopes, or
  guarantee precise note source separation. We group repeated events of the
  same pitch into one pitch-index WAV, though the events are recorded separately.
- Near-perfect additive reconstruction is achieved by retaining original
  spectral information, **not** by generating new instrument timbre. Replacing
  masked stems with DDSP synthesis will require note envelopes, voice allocation,
  transient handling and gain matching.
- ONNX Runtime and `nmp.onnx` were not available in the isolated validation
  environment. The neural adapter has **not yet been executed with the real
  pretrained model or compiled with MSVC**. The decoder/projection tests and
  the original spectral tests pass under Linux/GCC in Release mode.

## Technical references

- Spotify Basic Pitch: https://github.com/spotify/basic-pitch
- Spotify inference interface: https://github.com/spotify/basic-pitch/blob/main/basic_pitch/inference.py
- Spotify constants: https://github.com/spotify/basic-pitch/blob/main/basic_pitch/constants.py
- ONNX Runtime C++: https://onnxruntime.ai/docs/get-started/with-cpp.html
