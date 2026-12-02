#!/usr/bin/env python3
"""Reproducible, song-aligned valence/arousal comparisons with Essentia DEAM.

Official model chain (not a heuristic):
  16-kHz mono -> MSD MusiCNN embeddings -> DEAM regression head
  Head output order: (valence, arousal), both on the 1..9 annotation scale.

This script is deliberately decoupled from the C++ separation and DDSP renderer.
It is intended to run in Linux/WSL2 with the essentia-tensorflow package.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Callable
from urllib.request import urlopen
from xml.sax.saxutils import escape

import numpy as np

MODEL_ASSETS = {
    'msd-musicnn-1.pb': 'https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.pb',
    'deam-msd-musicnn-2.pb': 'https://essentia.upf.edu/models/classification-heads/deam/deam-msd-musicnn-2.pb',
}
EMOMUSIC_VGGISH_ASSETS = {
    'audioset-vggish-3.pb': 'https://essentia.upf.edu/models/feature-extractors/vggish/audioset-vggish-3.pb',
    'emomusic-audioset-vggish-2.pb': 'https://essentia.upf.edu/models/classification-heads/emomusic/emomusic-audioset-vggish-2.pb',
}
EMOMUSIC_VGGISH_INFO = 'https://essentia.upf.edu/models/classification-heads/emomusic/emomusic-audioset-vggish-2.json'

MODEL_INFO = 'https://essentia.upf.edu/models/classification-heads/deam/deam-msd-musicnn-2.json'
SR = 16000
PATCH_SEC = 3.0
PATCH_HOP_SEC = 1.5


@dataclass(frozen=True)
class AudioStats:
    duration: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    peak: float


## @brief Handle rms dbfs.
# @param samples Audio sample buffer.
# @return Value of type float.
def rms_dbfs(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(np.asarray(samples, dtype=np.float64)))))
    return 20 * math.log10(max(rms, 1e-12))


## @brief Handle audio stats.
# @param path Filesystem path.
# @return Value of type AudioStats.
def audio_stats(path: Path) -> AudioStats:
    import soundfile as sf
    info = sf.info(path)

    samples, sr = sf.read(path, dtype='float32', always_2d=True)
    return AudioStats(len(samples) / sr, sr, samples.shape[1], rms_dbfs(samples), float(np.max(np.abs(samples))))


## @brief Compute the SHA-256 fingerprint of a file.
# @param path Filesystem path.
# @return Hexadecimal SHA-256 digest.
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()




## @brief Publish a small durable progress file so Windows can inspect a running job.
# @param output Output destination or result container.
# @param stage Stage.
# @param message Message.
# @param completed Completed.
# @param total Total.
def record_progress(output: Path, stage: str, message: str, *, completed: int | None = None,
                    total: int | None = None) -> None:
    """Publish a small durable progress file so Windows can inspect a running job."""
    output.mkdir(parents=True, exist_ok=True)
    status = dict(stage=stage, message=message,
                  updated_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    if completed is not None:
        status['completed'] = completed
    if total is not None:
        status['total'] = total
    tmp = output / 'progress.json.tmp'
    tmp.write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
    tmp.replace(output / 'progress.json')
    print(f'[MER] {stage}: {message}', flush=True)


## @brief Write partial csv.
# @param output Output destination or result container.
# @param filename Filename.
# @param rows Rows to process.
def write_partial_csv(output: Path, filename: str, rows: list[dict]) -> None:
    if not rows:
        return
    with (output / filename).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

## @brief Atomically download the exact official weights required by one classifier.
# @param model_dir Model dir.
# @param download Whether downloading missing model files is allowed.
# @param assets Assets.
# @return Value of type dict[str, Path].
def ensure_named_models(model_dir: Path, download: bool, assets: dict[str, str]) -> dict[str, Path]:
    """Atomically download the exact official weights required by one classifier."""
    model_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for filename, url in assets.items():
        dest = model_dir / filename
        if not dest.exists():
            if not download:
                raise FileNotFoundError(f'Missing {dest}; rerun with --download-models to fetch official Essentia weights')
            print(f'Downloading official model {filename} ...', flush=True)

            with tempfile.NamedTemporaryFile(dir=model_dir, prefix=filename + '.', suffix='.tmp', delete=False) as tmp:
                temp_path = Path(tmp.name)
                try:
                    with urlopen(url, timeout=90) as response:
                        transferred = 0
                        last_msg_at = 0
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            tmp.write(block)
                            transferred += len(block)
                            if transferred - last_msg_at >= 8 * 1024 * 1024:
                                print(f'  {filename}: downloaded {transferred / (1024 * 1024):.1f} MiB', flush=True)
                                last_msg_at = transferred
                except Exception:
                    temp_path.unlink(missing_ok=True)
                    raise
            temp_path.replace(dest)
        if dest.stat().st_size < 2048:
            raise ValueError(f'Model file is unexpectedly small: {dest}')
        result[filename] = dest
        print(f'Model ready: {dest.name} ({dest.stat().st_size / (1024*1024):.1f} MiB)', flush=True)
    return result



## @brief Backwards-compatible DEAM downloader.
# @param model_dir Model dir.
# @param download Whether downloading missing model files is allowed.
# @return Value of type dict[str, Path].
def ensure_models(model_dir: Path, download: bool) -> dict[str, Path]:
    """Backwards-compatible DEAM downloader."""
    return ensure_named_models(model_dir, download, MODEL_ASSETS)


## @brief Require essentia.
# @return Result of require essentia.
def require_essentia():
    try:
        import essentia.standard as es
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            'Cannot load essentia-tensorflow. This package is not distributed as a native Windows wheel; '
            'use WSL2/Ubuntu and install essentia-tensorflow in a Python virtual environment. '
            'See docs/VALENCE_AROUSAL.md.'
        ) from exc
    return es


class DeamMer:
    """Official Essentia model chain, loaded once and shared across inputs."""
    ## @brief Initialize the instance.
    # @param assets Assets.
    # @param es Es.
    def __init__(self, assets: dict[str, Path], es=None):
        if es is None:
            es = require_essentia()
        self.es = es
        self.embedding = es.TensorflowPredictMusiCNN(
            graphFilename=str(assets['msd-musicnn-1.pb']), output='model/dense/BiasAdd')
        self.head = es.TensorflowPredict2D(
            graphFilename=str(assets['deam-msd-musicnn-2.pb']), output='model/Identity')

    ## @brief Handle predict.
    # @param audio_path Audio path.
    # @return Value of type np.ndarray.
    def predict(self, audio_path: Path) -> np.ndarray:
        mono = self.es.MonoLoader(filename=str(audio_path), sampleRate=SR, resampleQuality=4)()
        embeddings = self.embedding(mono)
        scores = np.asarray(self.head(embeddings), dtype=np.float64)
        if scores.ndim == 1 and scores.size == 2:
            scores = scores.reshape(1, 2)
        if scores.ndim != 2 or scores.shape[1] != 2 or scores.shape[0] == 0:
            raise ValueError(f'Unexpected Essentia DEAM prediction shape: {scores.shape}; expected [patches, 2]')
        if not np.isfinite(scores).all():
            raise ValueError(f'Non-finite DEAM predictions for {audio_path}')
        return scores



class EmomusicVggishMer:
    """Official Essentia AudioSet VGGish -> emoMusic valence/arousal head.

    Audio and prediction ordering are matched to Essentia's published example.
    """
    ## @brief Initialize the instance.
    # @param assets Assets.
    # @param es Es.
    def __init__(self, assets: dict[str, Path], es=None):
        if es is None:
            es = require_essentia()
        self.es = es
        self.embedding = es.TensorflowPredictVGGish(
            graphFilename=str(assets['audioset-vggish-3.pb']),
            output='model/vggish/embeddings')
        self.head = es.TensorflowPredict2D(
            graphFilename=str(assets['emomusic-audioset-vggish-2.pb']),
            output='model/Identity')

    ## @brief Handle predict.
    # @param audio_path Audio path.
    # @return Value of type np.ndarray.
    def predict(self, audio_path: Path) -> np.ndarray:
        mono = self.es.MonoLoader(filename=str(audio_path), sampleRate=SR, resampleQuality=4)()
        embeddings = self.embedding(mono)
        scores = np.asarray(self.head(embeddings), dtype=np.float64)
        if scores.ndim == 1 and scores.size == 2:
            scores = scores.reshape(1, 2)
        if scores.ndim != 2 or scores.shape[1] != 2 or len(scores) == 0:
            raise ValueError(f'Unexpected EmoMusic/VGGish prediction shape: {scores.shape}; expected [patches,2]')
        if not np.isfinite(scores).all():
            raise ValueError(f'Non-finite EmoMusic/VGGish predictions for {audio_path}')
        return scores

## @brief Map DEAM's 1..9 range to Russell-style -1..+1, without hiding outliers.
# @param v V.
# @return Value of type float.
def to_unit(v: float) -> float:
    """Map DEAM's 1..9 range to Russell-style -1..+1, without hiding outliers."""
    return (float(v) - 5.0) / 4.0


## @brief Parse candidate.
# @param value Value to process.
# @return Value of type tuple[str, Path].
def parse_candidate(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise argparse.ArgumentTypeError('Candidate must use NAME=PATH, for example Sitar=/path/to/sitar_mix.wav')
    name, path = value.split('=', 1)
    name = name.strip()
    if not name or not path.strip() or any(ch in name for ch in '/\\<>|:'):
        raise argparse.ArgumentTypeError(f'Invalid NAME=PATH candidate: {value}')
    return name, Path(path).expanduser()


## @brief Peak-safe, global-RMS alignment; doesn't compress, normalize per segment, or alter pitch.
# @param candidate Candidate.
# @param original Original.
# @param destination Destination path or object.
# @return Value of type tuple[Path, float].
def matched_candidate(candidate: Path, original: Path, destination: Path) -> tuple[Path, float]:
    """Peak-safe, global-RMS alignment; doesn't compress, normalize per segment, or alter pitch."""
    import soundfile as sf
    x, sr = sf.read(candidate, dtype='float32', always_2d=True)
    reference, ref_sr = sf.read(original, dtype='float32', always_2d=True)
    if sr != ref_sr or x.shape[0] != reference.shape[0]:
        raise ValueError('RMS matching requires equal durations and sampling rates')
    ref_rms = float(np.sqrt(np.mean(np.square(reference.astype(np.float64)))))
    src_rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    if src_rms < 1e-9 or ref_rms < 1e-9:
        raise ValueError('RMS matching requires non-silent input recordings')
    gain = ref_rms / src_rms
    peak = float(np.max(np.abs(x)))
    if peak * gain > 0.999:
        gain = 0.999 / peak
        print('WARNING: RMS match limited to avoid clipping; reported final levels may differ.', file=sys.stderr)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, x * gain, sr, subtype='FLOAT')
    return destination, 20 * math.log10(gain)




## @brief Match *all* conditions to one peak-safe RMS target, reference included.
# @param reference Reference.
# @param candidates Candidates.
# @param output Output destination or result container.
# @param peak_ceiling Peak ceiling.
# @return Tuple containing the resulting values.
def match_level_group(reference: Path, candidates: list[tuple[str, Path]],
                      output: Path, *, peak_ceiling: float = 0.999):
    """Match *all* conditions to one peak-safe RMS target, reference included.

    Matching every candidate independently to the unmodified reference is not
    always possible without clipping (e.g. the M3.16 Flute high-crest-factor
    render). A common target preserves gain-only processing and a shared MER
    baseline; no limiting, compression, or instrument-dependent exceptions.

    Returns (reference_matched, candidate_variants, level_control_metadata).
    Candidate variants are (name, path, gain_db). Original inputs are untouched.
    """
    import soundfile as sf
    if not 0 < peak_ceiling < 1:
        raise ValueError('Peak ceiling must be strictly between zero and one')
    if len({name for name, _ in candidates}) != len(candidates):
        raise ValueError('Duplicate candidate names for RMS matching')
    inputs = [('reference', reference)] + candidates
    records = []
    ref_rate = None
    ref_frames = None
    for name, path in inputs:
        samples, rate = sf.read(path, dtype='float32', always_2d=True)
        if ref_rate is None:
            ref_rate, ref_frames = rate, len(samples)
        if rate != ref_rate or len(samples) != ref_frames:
            raise ValueError(f'RMS matching requires identical sample rate and frame count: {name}')
        if not np.isfinite(samples).all():
            raise ValueError(f'Nonfinite audio samples: {name}')
        rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
        peak = float(np.max(np.abs(samples)))
        if rms < 1e-9 or peak < 1e-9:
            raise ValueError(f'RMS matching requires non-silent input: {name}')

        max_safe_rms = rms * peak_ceiling / peak
        records.append(dict(name=name, samples=samples, rate=rate, rms=rms,
                            peak=peak, max_safe_rms=max_safe_rms))
    target = min(records[0]['rms'], *(row['max_safe_rms'] for row in records))
    destination = output / 'level_matched_inputs'
    destination.mkdir(parents=True, exist_ok=True)
    variants = []
    gain_values = {}
    for index, rec in enumerate(records):
        gain = target / rec['rms']
        if rec['peak'] * gain > peak_ceiling * (1 + 1e-7):
            raise AssertionError('Peak-safe RMS target calculation failed')
        filename = 'reference_matched.wav' if index == 0 else rec['name'] + '_matched.wav'
        dest = destination / filename
        sf.write(dest, rec['samples'] * gain, rec['rate'], subtype='FLOAT')
        gain_db = float(20 * math.log10(gain))
        gain_values[rec['name']] = gain_db
        if index == 0:
            reference_matched = dest
        else:
            variants.append((rec['name'], dest, gain_db))
    limiting = [rec['name'] for rec in records
                if abs(20 * math.log10(rec['max_safe_rms'] / target)) < 0.0001]
    info = {'method': 'joint_peak_safe_rms_v1',
            'target_rms_dbfs': float(20 * math.log10(target)),
            'reference_original_rms_dbfs': float(20 * math.log10(records[0]['rms'])),
            'reference_gain_db': gain_values['reference'],
            'peak_ceiling': peak_ceiling,
            'target_limiting_inputs': limiting,
            'per_input_gain_db': gain_values}
    if target < records[0]['rms'] * (10 ** (-0.1/20)):
        print(f'INFO: Global peak-safe RMS target is {info["target_rms_dbfs"]:.3f} dBFS; '
              f'reference attenuated {info["reference_gain_db"]:.3f} dB to avoid clipping. '
              f'Limiting input(s): {", ".join(limiting)}.', file=sys.stderr)
    return reference_matched, variants, info


## @brief Create svg.
# @param results Results.
# @param dest Dest.
# @param title Title.
def make_svg(results: dict[str, np.ndarray], dest: Path, title: str) -> None:


    w, h = 630, 510
    cx, cy, r = 295, 258, 190
    palette = ['#264ea8', '#a34a2c', '#169379', '#9456aa', '#555e62', '#b48927']
    ## @brief Handle xy.
    # @param v V.
    # @param a First input.
    # @return Value of type tuple[float, float].
    def xy(v: float, a: float) -> tuple[float, float]:
        return cx + r * to_unit(v), cy - r * to_unit(a)
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="#fff"/>',
             f'<text x="28" y="34" fill="#222" font-family="Arial" font-size="18" font-weight="bold">{escape(title)}</text>',
             f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#aaa" stroke-width="1.4"/>',
             f'<path d="M{cx-r} {cy}H{cx+r} M{cx} {cy-r}V{cy+r}" stroke="#aaa"/>',
             f'<text x="{cx+r+10}" y="{cy+4}" font-family="Arial" font-size="12">Positive valence</text>',
             f'<text x="{cx-r-30}" y="{cy+4}" font-family="Arial" font-size="12">−</text>',
             f'<text x="{cx-24}" y="{cy-r-11}" font-family="Arial" font-size="12">High arousal</text>',
             f'<text x="{cx-25}" y="{cy+r+19}" font-family="Arial" font-size="12">Low arousal</text>']
    for i, (name, values) in enumerate(results.items()):
        color = palette[i % len(palette)]
        pts = [xy(float(x[0]), float(x[1])) for x in values]
        if len(pts) > 1:
            items.append(f'<polyline fill="none" stroke="{color}" stroke-opacity="0.65" stroke-width="1.5" points="' +
                         ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts) + '"/>')
        for x, y in pts:
            items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{color}" fill-opacity=".5"/>')
        mean_v, mean_a = np.mean(values, axis=0)
        x, y = xy(float(mean_v), float(mean_a))
        items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{color}" stroke="#fff" stroke-width="2"/>')
        yy = 65 + 23 * i
        items.append(f'<rect x="22" y="{yy-11}" width="9" height="9" fill="{color}"/>')
        items.append(f'<text x="37" y="{yy-3}" font-family="Arial" font-size="12">{escape(name)}</text>')
    items.append('<text x="26" y="493" font-family="Arial" font-size="10" fill="#666">Declared model scales normalized to −1..+1; patch timing is approximate.</text>')
    items.append('</svg>')
    dest.write_text('\n'.join(items), encoding='utf-8')


## @brief Validate alignment.
# @param ref_stats Ref stats.
# @param alt_stats Alt stats.
def validate_alignment(ref_stats: AudioStats, alt_stats: AudioStats) -> None:
    if abs(ref_stats.duration - alt_stats.duration) > 0.050:
        raise ValueError(f'Audio duration mismatch: reference {ref_stats.duration:.3f}s, candidate {alt_stats.duration:.3f}s; export aligned files first.')
    if min(ref_stats.duration, alt_stats.duration) < PATCH_SEC:
        raise ValueError('DEAM/MusiCNN requires at least approximately 3 seconds of music. Use the full 12-second clip.')


## @brief Handle evaluate.
# @param reference Reference.
# @param candidates Candidates.
# @param out Output destination.
# @param model Model.
# @param match_rms Match rms.
# @param models_info Models info.
# @param reference_label Reference label.
# @param target_unit Target unit.
# @return Value of type dict.
def evaluate(reference: Path, candidates: list[tuple[str, Path]], out: Path,
             model: DeamMer, match_rms: bool, models_info: dict,
             reference_label: str = 'Piano',
             target_unit: tuple[float, float] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ref_stats = audio_stats(reference)
    if ref_stats.duration < PATCH_SEC:
        raise ValueError('Reference recording is shorter than the ~3 s MusiCNN patch.')
    if not reference_label or any(ch in reference_label for ch in '/\\<>|:'):
        raise ValueError('Invalid reference label')
    if target_unit is not None and (len(target_unit) != 2 or
        not all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in target_unit)):
        raise ValueError('Emotion target must have two finite coordinates within [-1, +1]')
    variants: list[tuple[str, str, Path, float]] = [('original', reference_label, reference, 0.0)]
    used_names = {reference_label}
    for name, path in candidates:
        if name in used_names:
            raise ValueError(f'Duplicate instrument label: {name}')
        used_names.add(name)
        stats = audio_stats(path)
        validate_alignment(ref_stats, stats)
        variants.append(('original', name, path, 0.0))
        if match_rms:
            matched_path, gain_db = matched_candidate(path, reference, out / 'level_matched_inputs' / f'{name}_matched.wav')
            variants.append(('rms_matched', name, matched_path, gain_db))

    scores: dict[tuple[str, str], np.ndarray] = {}
    summaries: list[dict] = []
    patch_rows: list[dict] = []
    ref_pred = None
    record_progress(out, 'predicting', f'Starting {len(variants)} recordings', completed=0, total=len(variants))
    for index, (condition, name, file, gain_db) in enumerate(variants):
        record_progress(out, 'predicting', f'{index+1}/{len(variants)}: {name} ({condition})', completed=index, total=len(variants))
        started = time.perf_counter()
        vals = model.predict(file)
        print(f'[MER] {name} ({condition}) inference completed in {time.perf_counter()-started:.1f}s', flush=True)
        if ref_pred is None:
            ref_pred = vals
        if vals.shape[0] != ref_pred.shape[0]:
            raise ValueError(f'Patch count differs for {name}: {vals.shape[0]} vs {ref_pred.shape[0]}. Cannot compare time-aligned predictions.')
        scores[(condition, name)] = vals
        stats = audio_stats(file)
        mean_v, mean_a = np.mean(vals, axis=0)
        ref_mean_v, ref_mean_a = np.mean(ref_pred, axis=0)
        dv = float(mean_v - ref_mean_v)
        da = float(mean_a - ref_mean_a)
        target_distance = None
        target_improvement = None
        if target_unit is not None:
            target_distance = math.dist((to_unit(mean_v), to_unit(mean_a)), target_unit)
            ref_distance = math.dist((to_unit(ref_mean_v), to_unit(ref_mean_a)), target_unit)
            target_improvement = ref_distance - target_distance
        summaries.append(dict(condition=condition, instrument=name, input_file=str(file),
                              duration_sec=round(stats.duration, 4), windows=len(vals),
                              valence_1_9=round(float(mean_v), 5), arousal_1_9=round(float(mean_a), 5),
                              valence_unit=round(to_unit(mean_v), 5), arousal_unit=round(to_unit(mean_a), 5),
                              delta_valence_1_9=round(dv, 5), delta_arousal_1_9=round(da, 5),
                              delta_valence_unit=round(dv / 4, 5), delta_arousal_unit=round(da / 4, 5),
                              delta_distance_unit=round(math.hypot(dv, da) / 4, 5),
                              rms_dbfs=round(stats.rms_dbfs, 4), peak=round(stats.peak, 6),
                              applied_gain_db=round(gain_db, 4), sha256=sha256(file),
                              distance_to_target_unit=(round(target_distance, 6) if target_distance is not None else ''),
                              improvement_to_target_unit=(round(target_improvement, 6) if target_improvement is not None else '')))
        for i, (v, a) in enumerate(vals):
            patch_rows.append(dict(condition=condition, instrument=name, patch_index=i,
                                   time_center_estimate_sec=round(PATCH_HOP_SEC * i + PATCH_SEC/2, 3),
                                   valence_1_9=round(float(v), 6), arousal_1_9=round(float(a), 6),
                                   valence_unit=round(to_unit(v), 6), arousal_unit=round(to_unit(a), 6)))

        write_partial_csv(out, 'summary.partial.csv', summaries)
        write_partial_csv(out, 'time_series.partial.csv', patch_rows)
        record_progress(out, 'predicting', f'Completed {name} ({condition})', completed=index+1, total=len(variants))

    record_progress(out, 'reporting', 'Writing final CSVs and visualizations', completed=len(variants), total=len(variants))
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    with (out / 'time_series.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(patch_rows[0])); w.writeheader(); w.writerows(patch_rows)



    with (out / 'feedback_vectors.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ('condition', 'instrument', 'valence_unit', 'arousal_unit',
                  'delta_valence_unit', 'delta_arousal_unit', 'delta_distance_unit',
                  'distance_to_target_unit', 'improvement_to_target_unit', 'sha256')
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({k: row[k] for k in fields})

    metadata = dict(reference_label=reference_label,
                    target_unit=(list(target_unit) if target_unit is not None else None),
                    model_name='Essentia DEAM MSD-MusiCNN', model_reference=MODEL_INFO,
                    output_order=['valence', 'arousal'], score_scale_1_9=True,
                    normalization='(score-5)/4; no clipping', sample_rate_model=SR,
                    patch_seconds_nominal=PATCH_SEC, hop_seconds_nominal=PATCH_HOP_SEC,
                    note='Patch timestamps are approximate centers for default MusiCNN windows, not externally verified event times.',
                    model_files=models_info,
                    reference=str(reference), candidates=[dict(name=n, path=str(p)) for n,p in candidates],
                    level_matching=match_rms)
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    make_svg({f'{n} ({cond})': values for (cond, n), values in scores.items()}, out / 'circumplex.svg', f'{reference_label} vs transformed instruments')

    md = [f'# Valence/arousal comparison: {reference_label} reference', '',
          'Predictions from **Essentia DEAM MSD-MusiCNN**; values are model estimates, not human-validated emotional ratings.',
          '', '| Condition | Instrument | Valence (1–9) | Arousal (1–9) | ΔV (−1..+1) | ΔA (−1..+1) |',
          '|---|---|---:|---:|---:|---:|']
    for r in summaries:
        md.append(f"| {r['condition']} | {r['instrument']} | {r['valence_1_9']:.3f} | {r['arousal_1_9']:.3f} | {r['delta_valence_unit']:+.3f} | {r['delta_arousal_unit']:+.3f} |")
    if target_unit is not None:
        md += ['', f'Target circumplex coordinate: **V={target_unit[0]:+.3f}, A={target_unit[1]:+.3f}**.',
               'Positive target-improvement values mean a smaller predicted distance from that target.']
    md += ['', '### Interpretation',
           '- Positive ΔV means the model predicts more positive valence; positive ΔA means higher predicted arousal.',
           '- The original recording is the zero-delta reference. Differences are *not* causal evidence of perceived emotion.',
           '- The `rms_matched` condition tests sensitivity to global level differences; it does not equalize perceived loudness (LUFS).',
           '- Outputs use approximate, overlapping 3-second MusiCNN patches. Patch scores are correlated observations.',
           '- DEAM was not designed to guarantee robust predictions for synthetic instrument swaps; validate with human listening.',
           '- Keep the same model, preprocessing, level settings, and duration for future instrument comparisons.',
           '- A clean reconstruction may be used as a negative control: it should score nearly identically to the source.',
           '- The feedback vectors are for comparison and later search; they are not confidence intervals or proof of emotion change.',
           '', 'See `summary.csv`, `time_series.csv`, `metadata.json`, and `circumplex.svg` for measurements and reproducibility.']
    (out / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    for r in summaries:
        print(f"  {r['condition']:11s} {r['instrument']:12s} V={r['valence_1_9']:.3f} A={r['arousal_1_9']:.3f} ΔV={r['delta_valence_unit']:+.3f} ΔA={r['delta_arousal_unit']:+.3f}")
    record_progress(out, 'complete', 'All valence/arousal scores and reports written', completed=len(variants), total=len(variants))
    for partial in ('summary.partial.csv', 'time_series.partial.csv'):
        (out / partial).unlink(missing_ok=True)
    print(f'Wrote: {out.resolve()}')
    return dict(scores=scores, summary=summaries, time_series=patch_rows)


## @brief Register two independent pretrained VA regressors; plugins remain opt-in.
# @return Result of make registry.
def make_registry():
    """Register two independent pretrained VA regressors; plugins remain opt-in."""
    from emotion_classifiers import (ClassifierRegistry, EssentiaDeamAdapter,
                                     EssentiaEmomusicVggishAdapter)
    registry = ClassifierRegistry()

    ## @brief Create deam.
    # @param context Context.
    # @return Result of create deam.
    def create_deam(context):
        context.progress('Checking/downloading official Essentia DEAM models')
        assets = ensure_models(context.models_root, context.download_models)
        model_info = {
            key: dict(sha256=sha256(path), bytes=path.stat().st_size, url=MODEL_ASSETS[key])
            for key, path in assets.items()
        }
        context.progress('Initializing DEAM/MusiCNN model graphs')
        return EssentiaDeamAdapter(DeamMer(assets), model_info)

    registry.register(EssentiaDeamAdapter.INFO, create_deam)

    ## @brief Create emomusic vggish.
    # @param context Context.
    # @return Result of create emomusic vggish.
    def create_emomusic_vggish(context):
        context.progress('Checking/downloading official Essentia EmoMusic/VGGish models')
        assets = ensure_named_models(context.models_root, context.download_models,
                                     EMOMUSIC_VGGISH_ASSETS)
        provenance = {
            key: dict(sha256=sha256(path), bytes=path.stat().st_size,
                      url=EMOMUSIC_VGGISH_ASSETS[key])
            for key, path in assets.items()
        }
        context.progress('Initializing EmoMusic/AudioSet-VGGish model graphs')
        return EssentiaEmomusicVggishAdapter(EmomusicVggishMer(assets), provenance)

    registry.register(EssentiaEmomusicVggishAdapter.INFO, create_emomusic_vggish)
    return registry


## @brief Execute the command-line entry point.
# @param argv Command-line arguments.
# @return Process exit status.
def main(argv=None) -> int:
    from emotion_classifiers import ModelContext, load_explicit_plugin
    from emotion_pipeline import read_config, run_evaluation

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument('--reference', type=Path, help='Original aligned recording')
    p.add_argument('--candidate', action='append', type=parse_candidate,
                   help='NAME=PATH; repeat for additional transformed instruments')
    p.add_argument('--output', type=Path)
    p.add_argument('--reference-only', action='store_true', help='Evaluate the original recording without candidates')
    p.add_argument('--models', type=Path, default=Path(__file__).resolve().parents[1] / 'models' / 'mer')
    p.add_argument('--download-models', action='store_true')
    p.add_argument('--match-rms', action='store_true')
    p.add_argument('--reference-label', default='Original')
    p.add_argument('--target-valence-unit', type=float, default=None)
    p.add_argument('--target-arousal-unit', type=float, default=None)
    p.add_argument('--classifier-config', type=Path,
                   default=Path(__file__).resolve().parents[1] / 'config' / 'emotion_classifiers.json',
                   help='Enabled classifiers, weights, and ensemble method')
    p.add_argument('--classifier', action='append', default=None,
                   help='Explicit classifier id; repeat for multiple (overrides config model selection)')
    p.add_argument('--classifier-plugin', action='append', type=Path, default=[],
                   help='Explicit local .py adapter (TRUSTED CODE); repeat for multiple')
    p.add_argument('--ensemble', choices=('none', 'weighted_mean', 'median'),
                   help='Override ensemble method from config')
    p.add_argument('--list-classifiers', action='store_true',
                   help='Show registered models without loading TensorFlow or audio')
    args = p.parse_args(argv)
    try:
        registry = make_registry()
        for plugin in args.classifier_plugin:
            load_explicit_plugin(plugin, registry)
        if args.list_classifiers:
            for info in registry.available():
                print(f'{info.identifier:22s} {info.display_name} | scale {info.score_min:g}..{info.score_max:g} | {info.dataset}')
            return 0
        if args.reference is None or args.output is None or (not args.candidate and not args.reference_only):
            p.error('--reference and --output plus --candidate or --reference-only are required')
        if args.reference_only and (args.candidate or args.match_rms):
            p.error('--reference-only cannot be combined with --candidate or --match-rms')
        record_progress(args.output, 'startup', 'Validating audio and choosing registered classifiers')
        ref = args.reference.expanduser().resolve(strict=True)
        candidates = [(n, path.expanduser().resolve(strict=True)) for n, path in (args.candidate or [])]
        if (args.target_valence_unit is None) != (args.target_arousal_unit is None):
            raise ValueError('Both --target-valence-unit and --target-arousal-unit must be supplied together')
        target = None if args.target_valence_unit is None else (args.target_valence_unit, args.target_arousal_unit)
        if args.classifier_config.is_file():
            configured, method = read_config(args.classifier_config, registry)
        else:
            if args.classifier is None:
                raise FileNotFoundError(f'Classifier config not found: {args.classifier_config}')
            configured, method = [], 'none'
        if args.classifier:
            if len(set(args.classifier)) != len(args.classifier):
                raise ValueError('--classifier ids must be unique')
            known_weights = dict(configured)
            configured = [(id, known_weights.get(id, 1.0)) for id in args.classifier]
        if args.ensemble is not None:
            method = args.ensemble
        context = ModelContext(args.models, args.download_models,
                               progress=lambda message: record_progress(args.output, 'models', message))
        run_evaluation(reference=ref, candidates=candidates, output=args.output,
            classifier_ids=configured, registry=registry, model_context=context,
            ensemble=method, rms_match=args.match_rms,
            reference_label=args.reference_label, target_unit=target, legacy=sys.modules[__name__])
        return 0
    except Exception as exc:
        if args.output is not None:
            try:
                record_progress(args.output, 'failed', f'{type(exc).__name__}: {exc}')
            except Exception:
                pass
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
