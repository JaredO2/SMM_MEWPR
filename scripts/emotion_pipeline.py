"""Model-agnostic valence/arousal evaluation, provenance, and disagreement.

Scores from different regressors are compared on a *declared* normalized
[-1,+1] coordinate scale. This rescaling does NOT make models calibrated or
statistically independent. Ensembles aggregate means, never misaligned frames.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable
import numpy as np

from emotion_classifiers import ClassifierRegistry, IEmotionClassifier, ModelContext


## @brief Write csv.
# @param path Filesystem path.
# @param rows Rows to process.
# @param fields Field names.
def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows and fields is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fields or list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


## @brief Read config.
# @param path Filesystem path.
# @param registry Instrument registry.
# @return Value of type tuple[list[tuple[str, float]], str].
def read_config(path: Path, registry: ClassifierRegistry) -> tuple[list[tuple[str, float]], str]:
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    if config.get('schema_version') != 1:
        raise ValueError('Classifier config must have schema_version=1')
    entries = config.get('classifiers')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Classifier config needs at least one classifier')
    active = []
    seen = set()
    for entry in entries:
        identifier = entry['id']
        if identifier in seen:
            raise ValueError(f'Duplicate classifier in config: {identifier}')
        seen.add(identifier)
        if not registry.has(identifier):
            raise ValueError(f'Unregistered classifier {identifier}; explicitly load its plugin first')
        enabled = entry.get('enabled', True)
        if not isinstance(enabled, bool):
            raise ValueError(f'enabled must be boolean for {identifier}')
        weight = entry.get('weight', 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f'weight must be a finite positive number for {identifier}')
        if enabled:
            active.append((identifier, float(weight)))
    if not active:
        raise ValueError('No classifiers are enabled')
    method = config.get('ensemble', {}).get('method', 'weighted_mean')
    if method not in ('none', 'weighted_mean', 'median'):
        raise ValueError('ensemble.method must be none, weighted_mean, or median')
    return active, method


## @brief Handle ensemble means.
# @param unit_values Unit values.
# @param weights Weights.
# @param method Method.
# @return Value of type np.ndarray.
def ensemble_means(unit_values: np.ndarray, weights: np.ndarray, method: str) -> np.ndarray:
    if method == 'weighted_mean':
        return np.average(unit_values, axis=0, weights=weights)
    if method == 'median':
        return np.median(unit_values, axis=0)
    raise ValueError(f'Unsupported ensemble method: {method}')


## @brief Evaluate multiple classifiers; keep predictions, time grids and hashes separate.
# @param reference Reference.
# @param candidates Candidates.
# @param output Output destination or result container.
# @param classifier_ids Classifier ids.
# @param registry Instrument registry.
# @param model_context Model context.
# @param ensemble Ensemble.
# @param rms_match Rms match.
# @param reference_label Reference label.
# @param target_unit Target unit.
# @param legacy Legacy.
# @return Value of type dict.
def run_evaluation(*, reference: Path, candidates: list[tuple[str, Path]], output: Path,
                   classifier_ids: list[tuple[str, float]], registry: ClassifierRegistry,
                   model_context: ModelContext, ensemble: str, rms_match: bool,
                   reference_label: str, target_unit: tuple[float, float] | None,
                   legacy) -> dict:
    """Evaluate multiple classifiers; keep predictions, time grids and hashes separate.

    `legacy` is the working Milestone 3.12 helper module supplying audio I/O,
    progress, SHA-256, RMS-match, and the existing circumplex graphic.
    """
    if rms_match and not candidates:
        raise ValueError('Level matching requires a comparison candidate')
    if not classifier_ids:
        raise ValueError('No classifiers selected')
    if ensemble not in ('none', 'weighted_mean', 'median'):
        raise ValueError(f'Invalid ensemble: {ensemble}')
    if not reference_label or any(ch in reference_label for ch in '/\\<>|:'):
        raise ValueError('Invalid reference label')
    if target_unit is not None and (len(target_unit) != 2 or
        not all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in target_unit)):
        raise ValueError('Emotion target must be in [-1,+1]')
    if len(set(n for n, _ in candidates + [(reference_label, reference)])) != len(candidates) + 1:
        raise ValueError('Duplicate reference or candidate label')
    output.mkdir(parents=True, exist_ok=True)
    ref_stats = legacy.audio_stats(reference)
    variants = [('original', reference_label, reference, 0.0)]
    for name, path in candidates:
        stats = legacy.audio_stats(path)
        if abs(ref_stats.duration - stats.duration) > 0.050:
            raise ValueError(f'Audio duration mismatch: reference {ref_stats.duration:.3f}s, candidate {stats.duration:.3f}s')
    level_control = None
    matched_variants = {}
    if rms_match:
        matched_ref, matched, level_control = legacy.match_level_group(
            reference, candidates, output)
        variants.append(('rms_matched', reference_label, matched_ref,
                         level_control['reference_gain_db']))
        matched_variants = {name: (path, gain) for name, path, gain in matched}
    for name, path in candidates:
        variants.append(('original', name, path, 0.0))
        if rms_match:
            matched_path, gain = matched_variants[name]
            variants.append(('rms_matched', name, matched_path, gain))
    n_total = len(classifier_ids) * len(variants)
    legacy.record_progress(output, 'initializing', f'Creating {len(classifier_ids)} classifier(s)', completed=0, total=n_total)

    summaries: list[dict] = []
    time_rows: list[dict] = []
    per_model_scores: dict[str, dict[tuple[str, str], np.ndarray]] = {}
    per_model_info: dict[str, dict] = {}
    progress = 0
    for identifier, weight in classifier_ids:
        legacy.record_progress(output, 'models', f'Loading {identifier}', completed=progress, total=n_total)
        model: IEmotionClassifier = registry.create(identifier, model_context)
        model_info = model.info
        if model_info.frame_seconds is not None and ref_stats.duration < model_info.frame_seconds:
            raise ValueError(f'{identifier} requires at least {model_info.frame_seconds:g} seconds of audio')
        per_model_info[identifier] = dict(asdict(model_info), weight=weight, provenance=model.provenance())
        per_model_scores[identifier] = {}
        model_rows = []
        model_windows = []
        reference_means = {}
        reference_times = {}
        for cond, name, path, gain_db in variants:
            legacy.record_progress(output, 'predicting', f'{identifier}: {name} ({cond})', completed=progress, total=n_total)
            prediction = model.predict(path)
            unit = prediction.normalized(model_info)
            means = unit.mean(axis=0)
            if name == reference_label:
                reference_means[cond] = means
                reference_times[cond] = prediction.centers_sec
            else:
                if cond not in reference_means:
                    raise ValueError(f'Missing condition-specific reference for {name}: {cond}')
                times = reference_times[cond]
                if len(prediction.centers_sec) != len(times) or not np.allclose(
                    prediction.centers_sec, times, rtol=0, atol=0.051):
                    raise ValueError(f'{identifier} returned unaligned time grids for {name}; compare aligned files or fix classifier preprocessing')
            per_model_scores[identifier][(cond, name)] = unit
            delta = means - reference_means[cond]
            reference_mean = reference_means[cond]
            target_distance = None
            target_improvement = None
            if target_unit is not None:
                target_distance = math.dist(means, target_unit)
                target_improvement = math.dist(reference_mean, target_unit) - target_distance
            stats = legacy.audio_stats(path)
            row = dict(classifier_id=identifier, classifier_name=model_info.display_name,
                condition=cond, instrument=name, input_file=str(path),
                duration_sec=round(stats.duration, 4), windows=len(unit),

                valence_1_9=round(float(5 + 4 * means[0]), 5),
                arousal_1_9=round(float(5 + 4 * means[1]), 5),
                valence_unit=round(float(means[0]), 5), arousal_unit=round(float(means[1]), 5),
                delta_valence_1_9=round(float(4 * delta[0]), 5),
                delta_arousal_1_9=round(float(4 * delta[1]), 5),
                delta_valence_unit=round(float(delta[0]), 5),
                delta_arousal_unit=round(float(delta[1]), 5),
                delta_distance_unit=round(float(np.linalg.norm(delta)), 5),
                raw_valence=round(float(prediction.raw_scores[:,0].mean()), 6),
                raw_arousal=round(float(prediction.raw_scores[:,1].mean()), 6),
                raw_scale_min=model_info.score_min, raw_scale_max=model_info.score_max,
                rms_dbfs=round(stats.rms_dbfs, 4), peak=round(stats.peak, 6),
                applied_gain_db=round(gain_db, 4), sha256=legacy.sha256(path),
                distance_to_target_unit=round(target_distance, 6) if target_distance is not None else '',
                improvement_to_target_unit=round(target_improvement, 6) if target_improvement is not None else '')
            summaries.append(row)
            model_rows.append(row)
            for idx, ((v, a), (rv, ra), ts) in enumerate(zip(unit, prediction.raw_scores, prediction.centers_sec)):
                frame_row = dict(classifier_id=identifier, condition=cond, instrument=name,
                    patch_index=idx, time_center_estimate_sec=round(float(ts), 4),
                    valence_1_9=round(float(5 + 4*v), 6), arousal_1_9=round(float(5 + 4*a), 6),
                    valence_unit=round(float(v), 6), arousal_unit=round(float(a), 6),
                    raw_valence=round(float(rv), 6), raw_arousal=round(float(ra), 6))
                time_rows.append(frame_row)
                model_windows.append(frame_row)
            progress += 1
            legacy.write_partial_csv(output, 'summary.partial.csv', summaries)
            legacy.write_partial_csv(output, 'time_series.partial.csv', time_rows)
            legacy.record_progress(output, 'predicting', f'Completed {identifier}: {name}', completed=progress, total=n_total)
        model_out = output / 'classifiers' / identifier
        write_csv(model_out / 'summary.csv', model_rows)
        write_csv(model_out / 'time_series.csv', model_windows)
        (model_out / 'model.json').write_text(json.dumps(per_model_info[identifier], indent=2) + '\n', encoding='utf-8')

    legacy.record_progress(output, 'reporting', 'Calculating model spread and ensemble means', completed=progress, total=n_total)
    write_csv(output / 'summary.csv', summaries)
    write_csv(output / 'time_series.csv', time_rows)
    weights = np.array([weight for _, weight in classifier_ids], dtype=float)
    aggregate_rows: list[dict] = []
    disagreement_rows: list[dict] = []
    feedback_rows: list[dict] = []
    for row in summaries:
        feedback_rows.append({k: row[k] for k in ('classifier_id','condition','instrument','valence_unit','arousal_unit',
            'delta_valence_unit','delta_arousal_unit','delta_distance_unit','distance_to_target_unit',
            'improvement_to_target_unit','sha256')})
    for cond, name, path, _ in variants:
        key = (cond, name)
        values = np.vstack([per_model_scores[id][key].mean(axis=0) for id, _ in classifier_ids])
        multiple = len(values) > 1
        disagreement_rows.append(dict(condition=cond, instrument=name, classifier_count=len(values),
            valence_std_unit=round(float(np.std(values[:,0])), 6) if multiple else '',
            arousal_std_unit=round(float(np.std(values[:,1])), 6) if multiple else '',
            valence_range_unit=round(float(np.ptp(values[:,0])), 6) if multiple else '',
            arousal_range_unit=round(float(np.ptp(values[:,1])), 6) if multiple else '',
            note='Inter-model spread, not statistical uncertainty' if multiple else 'N/A: one classifier; no disagreement estimate'))
        if ensemble != 'none' and len(classifier_ids) > 1:
            ref_values = np.vstack([per_model_scores[id][(cond, reference_label)].mean(axis=0)
                                    for id, _ in classifier_ids])
            avg = ensemble_means(values, weights, ensemble)
            ref_avg = ensemble_means(ref_values, weights, ensemble)
            delta = avg - ref_avg
            dist = math.dist(avg, target_unit) if target_unit is not None else None
            improvement = math.dist(ref_avg, target_unit) - dist if dist is not None else None
            combined = dict(condition=cond, instrument=name, valence_unit=round(float(avg[0]), 6),
                arousal_unit=round(float(avg[1]), 6), delta_valence_unit=round(float(delta[0]), 6),
                delta_arousal_unit=round(float(delta[1]), 6),
                delta_distance_unit=round(float(np.linalg.norm(delta)), 6),
                distance_to_target_unit=round(dist,6) if dist is not None else '',
                improvement_to_target_unit=round(improvement,6) if improvement is not None else '',
                classifier_count=len(classifier_ids), method=ensemble,
                sha256=legacy.sha256(path))
            aggregate_rows.append(combined)
            feedback_rows.append(dict(classifier_id='ensemble', **{k: combined[k] for k in (
                'condition','instrument','valence_unit','arousal_unit','delta_valence_unit',
                'delta_arousal_unit','delta_distance_unit','distance_to_target_unit',
                'improvement_to_target_unit','sha256')}))
    write_csv(output / 'feedback_vectors.csv', feedback_rows)
    write_csv(output / 'model_disagreement.csv', disagreement_rows)
    write_csv(output / 'ensemble_summary.csv', aggregate_rows,
              fields=['condition','instrument','valence_unit','arousal_unit','delta_valence_unit','delta_arousal_unit',
                      'delta_distance_unit','distance_to_target_unit','improvement_to_target_unit',
                      'classifier_count','method','sha256'])

    metadata = dict(schema_version=3, created_utc=datetime.now(timezone.utc).isoformat(),
        reference=str(reference), reference_label=reference_label,
        candidates=[dict(name=n,path=str(p)) for n,p in candidates],
        classifier_models=per_model_info, weights={id:w for id,w in classifier_ids},
        ensemble_method=ensemble if len(classifier_ids)>1 else 'none (one model)',
        output_order=['valence','arousal'], normalized_scale='declared range -> [-1,1] (no clipping)',
        valence_1_9='Canonical display conversion 5 + 4*unit, not raw for non-DEAM models',
        target_unit=target_unit, level_matching=rms_match,
        level_matching_details=level_control,
        warning='Models may share datasets and bias. Inter-model spread is not a confidence interval. Overlapping windows are correlated.',
        cross_model_window_note='Aggregated means only: model time grids are preserved separately; no frame-wise ensemble interpolation.')
    if len(classifier_ids) == 1 and classifier_ids[0][0] == 'essentia_deam':
        info = per_model_info['essentia_deam']
        metadata.update(model_name=info['display_name'], model_reference=info['source'],
                        model_files=info['provenance'], sample_rate_model=info['sample_rate_hz'],
                        patch_seconds_nominal=info['frame_seconds'],
                        hop_seconds_nominal=info['hop_seconds'])
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')

    figure_inputs = {}
    for id, model_scores in per_model_scores.items():
        for (cond, name), arr in model_scores.items():
            figure_inputs[f'{id} {name} ({cond})'] = 5 + 4*arr
    legacy.make_svg(figure_inputs, output / 'circumplex.svg',
                    'Multi-model valence/arousal comparison' if candidates else 'Original recording: valence/arousal')
    report = ['# Modular valence/arousal evaluation', '',
        f'Reference: **{reference_label}**. {len(classifier_ids)} classifier(s); ensemble: `{ensemble}`.', '',
        '| Model | Condition | Instrument | V (unit) | A (unit) | ΔV | ΔA |',
        '|---|---|---|---:|---:|---:|---:|']
    for row in summaries:
        report.append(f"| {row['classifier_id']} | {row['condition']} | {row['instrument']} | {row['valence_unit']:+.3f} | {row['arousal_unit']:+.3f} | {row['delta_valence_unit']:+.3f} | {row['delta_arousal_unit']:+.3f} |")
    if aggregate_rows:
        report += ['', '### Ensemble of normalized model means',
            'Averaged **per-recording model means**, not frames on different time grids.', '',
            '| Condition | Instrument | V | A | ΔV | ΔA |','|---|---|---:|---:|---:|---:|']
        for row in aggregate_rows:
            report.append(f"| {row['condition']} | {row['instrument']} | {row['valence_unit']:+.3f} | {row['arousal_unit']:+.3f} | {row['delta_valence_unit']:+.3f} | {row['delta_arousal_unit']:+.3f} |")
    report += ['', '### Caveats',
        '- Scores are model predictions, not listener ratings or verified emotional effects.',
        '- Normalizing declared score ranges does not calibrate models or remove shared training-set bias.',
        '- `model_disagreement.csv` measures disagreement, not uncertainty or statistical significance.',
        '- Model-specific time windows are preserved; different window lengths are not mixed frame by frame.',
        '- Continue to include level-matched and reconstruction controls when testing instrumentation changes.', '']
    (output / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    legacy.record_progress(output, 'complete', 'Reports saved; all classifiers finished', completed=progress, total=n_total)
    for name in ('summary.partial.csv','time_series.partial.csv'):
        (output / name).unlink(missing_ok=True)
    return dict(summary=summaries, time_series=time_rows, ensemble=aggregate_rows, disagreement=disagreement_rows)
