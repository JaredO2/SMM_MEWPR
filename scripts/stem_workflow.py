"""Prepare composition routes and reintegrate replacements on the source clock."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_inventory import discover, probe
from music_functions import sha, separate_stems


## @brief Handle record.
# @param path Filesystem path.
# @return Mapping containing the computed records.
def record(path):
    path = Path(path).resolve(strict=True)
    info = probe(path, verify_decode=True, hashes=True)
    if info['status'] != 'decode_valid':
        raise ValueError('Invalid audio: ' + str(path))
    return dict(info, path=str(path))


## @brief Handle checked.
# @param item Item.
# @return Result of checked.
def checked(item):
    path = Path(item['path']).resolve(strict=True)
    if sha(path) != item['sha256']:
        raise ValueError('Audio fingerprint changed: ' + str(path))
    return path


## @brief Decode without resampling or changing the channel layout.
# @param path Filesystem path.
# @param timeout Maximum execution time.
# @return Tuple containing the resulting values.
def read_native(path, *, timeout=600):
    """Decode without resampling or changing the channel layout."""
    try:
        samples, rate = sf.read(path, dtype='float64', always_2d=True)
    except (RuntimeError, OSError):
        with tempfile.TemporaryDirectory() as temp:
            decoded = Path(temp) / 'audio.wav'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(path),
                            '-map', '0:a:0', '-c:a', 'pcm_f64le', str(decoded)],
                           check=True, capture_output=True, timeout=timeout)
            samples, rate = sf.read(decoded, dtype='float64', always_2d=True)
    if not len(samples) or samples.shape[1] not in (1, 2) or not np.isfinite(samples).all():
        raise ValueError('Invalid PCM: ' + str(path))
    return samples, rate


## @brief Handle source clock.
# @param items Items.
# @return Tuple containing the resulting values.
def source_clock(items):
    rates = {item['sample_rate'] for item in items}
    if not items or len(rates) != 1:
        raise ValueError('Mixed source sample rates require review; accompaniment will not be resampled')
    return rates.pop(), max(item['channels'] for item in items)


## @brief Handle channels for mix.
# @param samples Audio sample buffer.
# @param channels Audio channel count.
# @return Result of channels for mix.
def channels_for_mix(samples, channels):
    if samples.shape[1] == channels:
        return samples
    if samples.shape[1] == 1 and channels == 2:
        return np.repeat(samples, 2, axis=1)
    raise ValueError('Unsupported accompaniment channel mapping')


## @brief Handle accumulate.
# @param total Total.
# @param samples Audio sample buffer.
# @return Result of accumulate.
def accumulate(total, samples):
    if len(samples) > len(total):
        total = np.pad(total, ((0, len(samples) - len(total)), (0, 0)))
    total[:len(samples)] += samples
    return total


## @brief Handle source sum.
# @param items Items.
# @param timeout Maximum execution time.
# @return Tuple containing the resulting values.
def source_sum(items, *, timeout=600):
    rate, channels = source_clock(items)
    total = np.zeros((0, channels), dtype=np.float64)
    for item in items:
        samples, actual = read_native(checked(item), timeout=timeout)
        if actual != rate or samples.shape[1] != item['channels']:
            raise ValueError('Source clock mismatch')
        total = accumulate(total, channels_for_mix(samples, channels))
    if not np.isfinite(total).all():
        raise ValueError('Nonfinite source sum')
    return total, rate


## @brief Write mix.
# @param path Filesystem path.
# @param samples Audio sample buffer.
# @param rate Sample rate or rate parameter.
# @return Mapping containing the computed records.
def write_mix(path, samples, rate):
    if path.exists():
        raise FileExistsError(str(path))
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError('Invalid mixture PCM')
    sf.write(path, samples, rate, subtype='DOUBLE')
    peak = float(np.max(np.abs(samples)))
    return {'path': str(path), 'sha256': sha(path), 'sample_rate': rate,
            'channels': samples.shape[1], 'frames': len(samples), 'peak': peak,
            'above_full_scale': peak > 1, 'gain_db': 0.0}


## @brief Handle outside.
# @param path Filesystem path.
# @param root Project or workspace root directory.
def outside(path, root):
    if path == root or root in path.parents:
        raise ValueError('Output must be outside the input directory')


## @brief Prepare.
# @param primary Primary.
# @param output Output destination or result container.
# @param input_root Input root.
# @param settings Settings for the operation.
# @param analyze Analyze.
# @param write_json Write json.
# @param demucs_python Demucs python.
# @param demucs_device Demucs device.
# @param demucs_shifts Demucs shifts.
# @param demucs_timeout Demucs timeout.
# @return Result of prepare.
def prepare(primary, output, *, input_root, settings, analyze, write_json,
            demucs_python, demucs_device='cpu', demucs_shifts=0, demucs_timeout=3600):
    root = Path(input_root).resolve(strict=True)
    output = Path(output).resolve()
    outside(output, root)
    inventory = discover(root)
    primary = Path(primary).as_posix()
    cases = [c for c in inventory['cases'] if c['primary'] == primary]
    if len(cases) != 1:
        raise ValueError('Select an exact inventory primary path relative to the input root')
    case = cases[0]
    if case['route'] == 'blocked' or case['requires_orphan_review']:
        raise ValueError('Input requires review: ' + str(case['issues'] or case['review']))
    original = record(root / primary)
    sources = [dict(record(root / p), id=p) for p in case['matched_stems']]
    input_records = [original] + sources
    if len({r['path'] for r in input_records}) != len(input_records):
        raise ValueError('Duplicate source path')
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / 'route.json'
    report = {'schema': 'music.stem-route/1', 'status': 'running', 'input_root': str(root),
              'route': case['route'], 'case': case, 'original': original, 'sources': sources}
    write_json(manifest, report)
    try:
        original_mer = analyze(checked(original), output / 'original')
        report['original_scores'] = original_mer['scores']
        if case['requires_demucs']:
            if not Path(demucs_python).is_file():
                raise FileNotFoundError('Demucs Python not found: ' + str(demucs_python))
            print('Separating original mix with Demucs...', flush=True)
            paths = separate_stems(checked(original), output / 'separation', python=demucs_python,
                                   device=demucs_device, shifts=demucs_shifts,
                                   timeout=demucs_timeout, log=output / 'demucs.log')
            sources = [dict(record(p), id=k) for k, p in paths.items()]
            report['sources'] = sources
            report['separation_report'] = str(output / 'separation' / 'separation_report.json')
        if case['requires_reintegration']:
            total, rate = source_sum(sources, timeout=settings['audio']['decode_timeout_seconds'])
            report['source_sum'] = write_mix(output / 'source_sum.wav', total, rate)
            if case['requires_demucs']:
                control = analyze(output / 'source_sum.wav', output / 'separation_control')
                report['separation_control_scores'] = control['scores']
                report['separation_delta'] = {k: {axis: control['scores'][k][axis] - original_mer['scores'][k][axis]
                                                        for axis in ('valence', 'arousal')}
                                               for k in original_mer['scores']}
        else:
            report['sources'] = [dict(original, id=primary)]
        for item in input_records + report['sources']:
            checked(item)
        report['status'] = 'complete'
        write_json(manifest, report)
        return report
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        write_json(manifest, report)
        raise


## @brief Load route.
# @param path Filesystem path.
# @return Result of load route.
def load_route(path):
    path = Path(path).resolve(strict=True)
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != 'music.stem-route/1' or data.get('status') != 'complete':
        raise ValueError('Expected a completed route manifest')
    if data['route'] not in ('author_stems', 'demucs_required', 'standalone'):
        raise ValueError('Invalid route')
    checked(data['original'])
    sources = data['sources']
    if len({s['id'] for s in sources}) != len(sources) or len({s['path'] for s in sources}) != len(sources):
        raise ValueError('Duplicate route sources')
    for item in sources:
        checked(item)
    return data


## @brief Select.
# @param route_file Route file.
# @param source_id Source id.
# @param output Output destination or result container.
# @param confirmed_isolated Confirmed isolated.
# @param confirmed_stem_set Confirmed stem set.
# @param prepare_audio Prepare audio.
# @param write_json Write json.
# @param timeout Maximum execution time.
# @return Result of select.
def select(route_file, source_id, output, *, confirmed_isolated, confirmed_stem_set,
           prepare_audio, write_json, timeout=600):
    route = load_route(route_file)
    if not confirmed_isolated:
        raise ValueError('Confirm that the selected source is one isolated instrument')
    if route['route'] == 'author_stems' and not confirmed_stem_set:
        raise ValueError('Confirm that the supplied stem set is complete')
    matches = [s for s in route['sources'] if s['id'] == source_id]
    if len(matches) != 1:
        raise ValueError('Unknown source ID; inspect route.json')
    selected = matches[0]
    output = Path(output).resolve()
    outside(output, Path(route['input_root']))
    output.mkdir(parents=True, exist_ok=False)
    prepared = output / 'recognition_source.wav'
    audio = prepare_audio(checked(selected), prepared, timeout=timeout)
    if selected['sample_rate'] != audio['sample_rate']:
        source_pcm, source_rate = read_native(checked(selected), timeout=timeout)
        nonzero = np.flatnonzero(np.any(source_pcm != 0, axis=1))
        if not len(nonzero):
            raise ValueError('Selected source contains no signal')
        pcm, rate = sf.read(prepared, dtype='float32', always_2d=True)
        leading = min(len(pcm), math.ceil(nonzero[0] * rate / source_rate))
        end = min(len(pcm), math.ceil((nonzero[-1] + 1) * rate / source_rate))
        pcm[:leading] = 0
        pcm[end:] = 0
        energy = float(np.mean(pcm.astype(np.float64) ** 2))
        if energy <= 0 or not math.isfinite(energy):
            raise ValueError('Recognition source contains no usable signal')
        sf.write(prepared, pcm, rate, subtype='FLOAT')
        audio.update(prepared_sha256=sha(prepared), peak=float(np.max(np.abs(pcm))),
                     rms_dbfs=10 * math.log10(energy),
                     preserved_boundary_silence={'leading_frames': leading, 'trailing_frames': len(pcm) - end})
    checked(selected)
    result = {'schema': 'music.stem-selection/1', 'route_manifest': str(Path(route_file).resolve()),
              'route_sha256': sha(Path(route_file)), 'selected_id': source_id,
              'confirmed_isolated': True, 'confirmed_stem_set': bool(confirmed_stem_set),
              'recognition_audio': str(output / 'recognition_source.wav'), 'audio': audio}
    write_json(output / 'selection.json', result)
    return result


## @brief Handle adapt replacement.
# @param path Filesystem path.
# @param rate Sample rate or rate parameter.
# @param channels Audio channel count.
# @param timeout Maximum execution time.
# @return Tuple containing the resulting values.
def adapt_replacement(path, rate, channels, *, timeout=600):
    samples, native_rate = read_native(path, timeout=timeout)
    if native_rate != rate:
        nonzero = np.flatnonzero(np.any(samples != 0, axis=1))
        with tempfile.TemporaryDirectory() as temp:
            converted = Path(temp) / 'replacement.wav'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(path),
                            '-map', '0:a:0', '-ar', str(rate), '-c:a', 'pcm_f64le', str(converted)],
                           check=True, capture_output=True, timeout=timeout)
            result, actual = read_native(converted, timeout=timeout)
        expected = round(len(samples) * rate / native_rate)
        if actual != rate or abs(len(result) - expected) > 1 or result.shape[1] != samples.shape[1]:
            raise ValueError('Replacement conversion clock mismatch')
        if len(result) < expected:
            result = np.pad(result, ((0, expected - len(result)), (0, 0)))
        elif len(result) > expected:
            result = result[:expected]
        if len(nonzero):
            result[:math.ceil(nonzero[0] * rate / native_rate)] = 0
            result[math.ceil((nonzero[-1] + 1) * rate / native_rate):] = 0
        else:
            result[:] = 0
        samples = result
    original_channels = samples.shape[1]
    if original_channels == 2 and channels == 1:
        samples = samples.mean(axis=1, keepdims=True)
    else:
        samples = channels_for_mix(samples, channels)
    return samples, {'original_sample_rate': native_rate, 'output_sample_rate': rate,
                     'original_channels': original_channels, 'output_channels': channels,
                     'resampled': native_rate != rate, 'channel_mapping': original_channels != channels}


## @brief Handle reintegrate.
# @param selection_file Selection file.
# @param replacement Replacement.
# @param output Output destination or result container.
# @param write_json Write json.
# @param timeout Maximum execution time.
# @return Result of reintegrate.
def reintegrate(selection_file, replacement, output, *, write_json, timeout=600):
    selection = json.loads(Path(selection_file).read_text(encoding='utf-8'))
    if selection.get('schema') != 'music.stem-selection/1' or not selection.get('confirmed_isolated'):
        raise ValueError('Expected a confirmed selection')
    route_path = Path(selection['route_manifest'])
    if sha(route_path) != selection['route_sha256']:
        raise ValueError('Route manifest changed')
    route = load_route(route_path)
    if route['route'] == 'author_stems' and not selection.get('confirmed_stem_set'):
        raise ValueError('Supplied stem set not confirmed')
    if sha(Path(selection['recognition_audio'])) != selection['audio']['prepared_sha256']:
        raise ValueError('Recognition source changed')
    selected = [s for s in route['sources'] if s['id'] == selection['selected_id']]
    if len(selected) != 1 or selected[0]['sha256'] != selection['audio']['source_sha256']:
        raise ValueError('Selected source mismatch')
    replacement = Path(replacement).resolve(strict=True)
    if replacement in [Path(s['path']) for s in route['sources']] + [Path(route['original']['path']), Path(selection['recognition_audio'])]:
        raise ValueError('Replacement must be a separate generated file')
    generated = record(replacement)
    output = Path(output).resolve()
    outside(output, Path(route['input_root']))
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'music.reintegration/1', 'status': 'running', 'route': route['route'],
              'selected': selected[0], 'generated_input': generated}
    manifest = output / 'reintegration.json'
    write_json(manifest, report)
    try:
        if route['route'] == 'standalone':
            report.update(reintegration_bypassed=True, accompaniment=[], transformed=generated)
        else:
            accompaniment = [s for s in route['sources'] if s['id'] != selection['selected_id']]
            rate, channels = source_clock(route['sources'])
            total = np.zeros((0, channels), dtype=np.float64)
            for item in accompaniment:
                samples, actual = read_native(checked(item), timeout=timeout)
                if actual != rate or samples.shape[1] != item['channels']:
                    raise ValueError('Accompaniment clock mismatch')
                total = accumulate(total, channels_for_mix(samples, channels))

            source, actual = read_native(checked(selected[0]), timeout=timeout)
            if actual != rate:
                raise ValueError('Selected source clock mismatch')
            if len(total) < len(source):
                total = np.pad(total, ((0, len(source) - len(total)), (0, 0)))
            generated_pcm, adaptation = adapt_replacement(replacement, rate, channels, timeout=timeout)
            report['adaptation'] = adaptation
            report['replacement_native'] = write_mix(output / 'replacement_native.wav', generated_pcm, rate)
            report['transformed'] = write_mix(output / 'transformed_mix.wav', accumulate(total, generated_pcm), rate)
            report.update(reintegration_bypassed=False, accompaniment=accompaniment)
        for item in route['sources'] + [route['original'], generated]:
            checked(item)
        report['status'] = 'complete'
        write_json(manifest, report)
        return report
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        write_json(manifest, report)
        raise
