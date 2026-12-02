# Milestone 3.12.1 — WSL emotion runner reliability fix

This patch addresses two limitations of Milestone 3.12:

1. PowerShell 5.1 quoting of a nested `bash -c ... "$@"` can fail to forward
   arguments reliably. The runner now calls a real Bash wrapper using
   `wsl.exe --exec /bin/bash <script> <separate args>`.
2. Milestone 3.12 wrote its `summary.csv` only after the final model prediction.
   Long WSL inference therefore appeared to hang with no results. Each completed
   candidate now generates `summary.partial.csv`, `time_series.partial.csv`, and
   `progress.json`. When finished, the final files are written and the partial
   files are removed.

## Run preflight before inference

In PowerShell:

```powershell
$root = (Get-Location).Path
& "$root\scripts\Run-Hotel-Emotion.ps1" -CheckOnly
```

This verifies that WSL2 can start, the virtual environment exists, and Essentia
imports. It does not run TensorFlow inference or render Sitar audio.

## A minimal first run

```powershell
& "$root\scripts\Run-Hotel-Emotion.ps1" -Quick
```

This evaluates the **guitar reference and selected preset mode only**, without
RMS-matching or reconstruction controls. If the processing WAV was already
created, skip the timbre processor and provide it directly:

```powershell
& "$root\scripts\Run-Hotel-Emotion.ps1" -Quick -HybridWav "$root\hotel_perceptual_ab311\hybrid\sitar_mix.wav"
```

Use the *actual* path of a processed WAV if different. This avoids another
potentially lengthy C++ timbre render.

## Observe a running evaluation

```powershell
Get-Content "$root\hotel_emotion_312\mer_results\progress.json"
Import-Csv "$root\hotel_emotion_312\mer_results\summary.partial.csv"
```

`progress.json` records the latest stage and the completed/total count.
It may report `models` or `initializing` before the first partial CSV appears.

On a full run, inference scores the guitar, the untreated Sitar, and the
processed Sitar, with additional RMS-matched and reconstruction controls.
Each is a separate neural inference pass and is not guaranteed to finish in
real time, especially when the model cache is empty.

If the script exits with a nonzero status, inspect `progress.json`, any partial
CSVs, and the final error text. Do not confuse the close of the *invoked*
WSL process with shutting down WSL itself: the WSL VM can remain running after
individual commands exit normally.
