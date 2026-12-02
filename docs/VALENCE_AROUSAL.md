> **Milestone 3.13:** Emotion scoring now uses an explicit classifier registry; see
> [MODULAR_EMOTION_CLASSIFIERS.md](MODULAR_EMOTION_CLASSIFIERS.md). The
> pretrained Essentia DEAM scorer remains installed and enabled by default.

# Milestone 3.9 — Valence/arousal evaluation

This module measures **model-predicted** valence and arousal for an original piano
recording and its instrument-transformed renditions. It is independent of the
C++20 stem separator and `DDSPNativeSitar.exe`. It does not automatically
modify music or optimize toward a target yet.

## Model and interpretation

Uses the officially published Music Technology Group / Essentia **DEAM
MSD-MusiCNN** regression model, *not* hand-made spectral/emotion heuristics.

- Audio: mono at 16 kHz using Essentia's `MonoLoader`.
- Embeddings: `TensorflowPredictMusiCNN` with `msd-musicnn-1.pb`, output
  `model/dense/BiasAdd`.
- Regression: `TensorflowPredict2D` with `deam-msd-musicnn-2.pb`, output
  `model/Identity`.
- Output order: **valence, arousal** (from model metadata).
- Native score scale: **1 to 9**. The circumplex plotting transform is
  `(score - 5) / 4`, yielding -1 to +1 for in-range predictions. Out-of-range
  model predictions are preserved, not silently clipped.
- Time series: MusiCNN's nominal 3-second windows with 1.5-second overlap;
  exported centers are approximate. The model is not guaranteed to predict
  meaningful emotion for every individual note or a 1.75-second excerpt.

Official references:
- https://essentia.upf.edu/models.html (section "Arousal/valence DEAM")
- https://essentia.upf.edu/models/classification-heads/deam/deam-msd-musicnn-2.json
- https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.pb
- https://essentia.upf.edu/models/classification-heads/deam/deam-msd-musicnn-2.pb

**IMPORTANT:** These are machine-estimated *perceived* affect dimensions,
not ground truth. DEAM was not designed to prove instrument swaps cause
human emotion changes. Validate important results with blinded human ratings
on loudness-matched clips. The model can be sensitive to synthesis artifacts,
loudness, timbre, and its training distribution.

## Windows setup: WSL2 Ubuntu

Essentia TensorFlow Python packages don't ship native Windows wheels, so keep
MSVC/CLion/DDSP on Windows and run only emotion classification in WSL2.
You can reuse an existing Ubuntu WSL2 installation.

In the **Ubuntu WSL terminal**, install the minimal runtime once:

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv libsndfile1
python3 -m venv "$HOME/.venvs/polyphony-mer"
"$HOME/.venvs/polyphony-mer/bin/python" -m pip install --upgrade pip
"$HOME/.venvs/polyphony-mer/bin/python" -m pip install essentia-tensorflow numpy soundfile
```

Use a supported CPython version from your Linux distribution. If pip reports
no matching `essentia-tensorflow` wheel, check your Python version / wheel
availability; don't attempt to install the Linux package in Windows PowerShell.

The first inference downloads two small-to-medium model files from the official
Essentia model host, stores them in the project under `models/mer`, and records
checksums of the exact models and audio inputs in the result metadata. An
Internet connection is required only for installation and model download.

## Run the baseline from CLion PowerShell (recommended)

After placing both WAVs in their existing project locations:

```powershell
$root = (Get-Location).Path
& "$root\scripts\Run-MERBaseline.ps1"
```

Expected input paths:

```text
SMM_MEWPR\
  looperman-l-5865995-0316361-beautiful-piano-chords-with-simple-melody.wav
  full_piano_sitar_050\sitar_mix.wav
```

To use other paths:

```powershell
& "$root\scripts\Run-MERBaseline.ps1" -Original 'audio_input/piano.wav' -Sitar 'audio_input/sitar_mix.wav'
```

The PowerShell wrapper converts Windows paths to WSL paths and launches
`~/.venvs/polyphony-mer/bin/python`. It does **not** alter your CMake project,
TensorFlow Lite, or ONNX Runtime installation.

### Direct WSL2 command

If the wrapper encounters Windows/WSL command-line quoting issues, run this
inside **Ubuntu WSL** instead:

```bash
cd .
"$HOME/.venvs/polyphony-mer/bin/python" scripts/mer_compare.py \
  --reference 'looperman-l-5865995-0316361-beautiful-piano-chords-with-simple-melody.wav' \
  --candidate 'Sitar=full_piano_sitar_050/sitar_mix.wav' \
  --output emotion_eval_39 \
  --download-models --match-rms
```

## Outputs

```text
emotion_eval_39/
  summary.csv             # Aggregate scores, deltas, RMS, file checksums
  time_series.csv         # Valence/arousal for each ~3 s patch
  metadata.json           # Model identifiers, checksums, sample rate, scales
  report.md               # Human-readable comparison + caveats
  circumplex.svg          # Valence vs arousal scatter/trajectory
  level_matched_inputs/   # Optional global-RMS-matched candidate WAV
```

The **raw** comparison compares the files as heard. The optional
`--match-rms` comparison computes a single global gain for each transformed
recording to bring it to the piano's RMS level, with peak protection; it does
not apply compression, per-frame normalization, or perceptual LUFS matching.
Both raw and matched results use the same pretrained model. An RMS difference
can influence arousal, so reporting both avoids hiding this confound.

- `delta_valence_unit = (candidate_mean_valence - piano_mean_valence) / 4`.
- `delta_arousal_unit = (candidate_mean_arousal - piano_mean_arousal) / 4`.
- `delta_distance_unit` is Euclidean distance between the two mean positions
  on the -1..+1 axes; it is **not** a statistical confidence measure.

The default comparisons require matching lengths (within 50 ms) and accept
WAV/other formats supported by libsndfile/Essentia. Use the same exact source
segment for every instrument.

## Additional instruments later

No model or training code changes are required to score another instrument:

```bash
"$HOME/.venvs/polyphony-mer/bin/python" scripts/mer_compare.py \
  --reference '/path/piano.wav' \
  --candidate 'Sitar=/path/sitar_mix.wav' \
  --candidate 'OtherInstrument=/path/other_instrument_mix.wav' \
  --output '/path/emotion_multi_instrument' \
  --download-models --match-rms
```

The evaluation pipeline is instrument-agnostic. A later feedback loop can call
this scorer after each synthesis candidate and compare predicted coordinates
to a user-defined valence/arousal target. For now, do not claim changes in
predicted scores reflect human emotion without listening experiments.

## Tests

`python3 -m unittest discover -s tests -p 'test_mer_compare.py' -v`

Tests use mock neural scores, **not** real DEAM model inference. Actual learned
model inference is unverified until Essentia and its models run on WSL2.
