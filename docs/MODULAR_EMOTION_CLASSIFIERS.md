# Milestone 3.13 — Modular emotion-classifier interface and registry

The valence/arousal evaluator now has an **explicit, opt-in classifier registry**.
This is an architecture upgrade; it **does not install a second pretrained
classifier**. The first and only registered production model is the previously
validated Essentia DEAM/MSD-MusiCNN regressor. More can be registered as local,
trusted Python adapters. All DDSP/Basic Pitch C++ sources and model settings
remain unchanged.

## Configuration

Edit `config/emotion_classifiers.json`:

```json
{
  "schema_version": 1,
  "classifiers": [
    {"id": "essentia_deam", "enabled": true, "weight": 1.0}
  ],
  "ensemble": {"method": "weighted_mean"}
}
```

Each model identifier must be registered before it can be selected. Use
`enabled=false` to exclude a model. Model weights must be finite positive
numbers. Supported ensemble methods: `none`, `weighted_mean`, and `median`.
An ensemble is generated **only when at least two models are enabled**.
The `median` method ignores numeric weights; `weighted_mean` uses them.

Unlike instrument timbre presets (`config/instruments/sitar.json`), classifier
configuration is independent of instrument. That allows comparisons to reuse
exactly the same scoring models for Guitar, Piano, Sitar, and later instruments.

## Quick checks (WSL2)

From Ubuntu WSL2, inside the project:

```bash
~/.venvs/polyphony-mer/bin/python scripts/mer_compare.py --list-classifiers
~/.venvs/polyphony-mer/bin/python -m unittest discover -s tests -p 'test_*mer*.py' -v
~/.venvs/polyphony-mer/bin/python -m unittest discover -s tests -p 'test_emotion_registry.py' -v
```

The model list does not require weights or load TensorFlow. The default
classifier is `essentia_deam`. Existing audio and trained model files are not
deleted or modified.

From CLion's PowerShell terminal:

```powershell
$root = (Get-Location).Path
& "$root\scripts\Run-Hotel-Emotion.ps1" -ListClassifiers
& "$root\scripts\Run-Hotel-Emotion.ps1" -Quick -SkipRendering
```

Use `-Quick` alone if the Hybrid audio does not already exist. The `-SkipRendering`
flag requires the output WAV to exist.

You can explicitly choose a registered model or override the ensemble mode:

```powershell
& "$root\scripts\Run-Hotel-Emotion.ps1" -Quick -Classifier @('essentia_deam') -EnsembleMode none
```

**No C++ rebuild or DDSP installer is required.** The patched files are
Python, PowerShell, JSON, docs, and tests.

## Interface contract

`IEmotionClassifier` (Python abstract base class) resides in
`scripts/emotion_classifiers.py`. Implementations supply:

- `info: ClassifierInfo`: unique `identifier`, display name, model version,
  training dataset, **native score minimum/maximum**, model provenance source,
  sample rate, and nominal patch/hop time when known.
- `predict(path: Path) -> EmotionPrediction`: a nonempty `(frames,2)` array of
  raw values in **(valence, arousal)** order, plus a timestamp for each frame.
- `provenance() -> dict`: model weight checksums, library version, preprocessing
  settings, or other reproducibility information.

Each adapter owns audio resampling, time-windowing, neural inference, and
validation specific to its own model. The evaluator normalizes a score `x`
from declared native bounds `[lo,hi]` to `(2*x - lo - hi)/(hi-lo)` for
comparison on the *same numeric* `[-1,+1]` coordinate system. Values outside
bounds are **not silently clipped**. A rescaled score is not necessarily
calibrated to another model's semantic interpretation of emotion.

### Register a new classifier

Create a trusted local Python file that exposes `register_classifiers(registry)`.
For example, this is an **interface sketch**, not a trained model:

```python
from pathlib import Path
import numpy as np
from emotion_classifiers import (
    IEmotionClassifier, ClassifierInfo, EmotionPrediction)

class MyValenceArousal(IEmotionClassifier):
    info = ClassifierInfo(
        identifier='my_model', display_name='My calibrated model',
        version='my-checkpoint-v1', dataset='My independent dataset',
        score_min=-1, score_max=1, sample_rate_hz=16000,
        source='https://example.invalid/my-model')

    def predict(self, wav: Path) -> EmotionPrediction:
        # Implement trained inference with model-specific preprocessing.
        # scores: numpy array [num_frames,2] with (valence,arousal).
        # centers: numpy array [num_frames], timestamps in seconds.
        scores, centers = run_trained_inference(wav)  # YOU implement this
        return EmotionPrediction(np.asarray(scores), np.asarray(centers))

    def provenance(self) -> dict:
        return {'checkpoint_sha256': 'fill_with_real_checksum'}


def register_classifiers(registry):
    registry.register(MyValenceArousal.info, lambda context: MyValenceArousal())
```

Enable a second model in JSON and explicitly load the local plugin:

```bash
~/.venvs/polyphony-mer/bin/python scripts/mer_compare.py \
  --classifier-plugin /path/to/trusted_model_adapter.py \
  --classifier-config config/emotion_classifiers.json \
  --reference /path/to/original.wav \
  --candidate 'Sitar_Hybrid=/path/to/sitar_mix.wav' \
  --output /path/to/multi_model_results --download-models
```

Or in PowerShell pass `-ClassifierPlugin 'scripts/trusted_model_adapter.py'`;
the runner converts Windows paths to WSL paths.

Loading a plugin **executes local Python code**. Only use a plugin you
personally trust. Model registry JSON can only select already registered
classifiers; it does not dynamically import code or download arbitrary models.

## Outputs / compatibility

The output folder continues to contain:

- `summary.csv` — one row per classifier, candidate, and condition. Retains the
  original `valence_1_9`, `arousal_1_9`, `valence_unit`, and delta columns, now
  adds `classifier_id`, raw model scores, and declared native score range.
- `time_series.csv` — one row per classifier / prediction window; each model's
  **own** timestamps are preserved.
- `feedback_vectors.csv` — same normalized vectors, with `classifier_id`.
- `circumplex.svg`, `report.md`, `metadata.json`, and `progress.json` — still
  generated. The SVG and report are placeholders for a richer visualization
  system to be designed later.

New outputs:

- `classifiers/<id>/summary.csv`, `classifiers/<id>/time_series.csv`, and
  `classifiers/<id>/model.json` — independent predictions and provenance.
- `model_disagreement.csv` — population SD and range of **model-mean** V/A
  predictions in normalized units (blank when there is only one classifier).
  **This is not an uncertainty estimate.**
- `ensemble_summary.csv` — weighted/median aggregate **only if 2+ models** are
  enabled. Combining per-song model means avoids averaging unrelated windows.
- `summary.partial.csv`, `time_series.partial.csv` — updated after each scored
  recording, retained if a later classifier fails.

For other classifiers' native scales, columns named `valence_1_9`/
`arousal_1_9` contain **canonical 1–9 display equivalents**, not the model's
raw outputs. See the separate `raw_valence`, `raw_arousal`, and scale fields.
For Essentia DEAM, the canonical and raw 1–9 values coincide.

## Interpretation limits

Multiple models may share DEAM or related training data, instruments,
preprocessing, or other biases. Their agreement does **not** establish unbiased
predictions. Normalizing a numeric range does not calibrate perceptual
semantics. Large inter-model disagreement is useful as a warning flag, not a
confidence interval. Overlapping windows are correlated. Human ratings remain
important for evaluating whether the transformations cause perceived emotional
changes. Model disagreement and ensemble results should be interpreted
alongside the individual predictions, not instead of them.
