"""A3: locked transcription, native replacement, reintegration and independent MER.
Run a sequential set; completed attempts are immutable, verified and reusable.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import csv
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import application as app
import instrument_registry as ir
import music_functions as mf
import stem_workflow as sw
from instrument_replacement.amplitude import match_gain, terminal_fade, rms
from instrument_replacement.native_helpers import headroom_info, stereo
from instrument_replacement.terminal_tail import trim_terminal


## @brief Read.
# @param path Filesystem path.
# @return Result of read.
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


## @brief Handle normalized.
# @param value Value to process.
# @return Result of normalized.
def normalized(value):
    return json.loads(json.dumps(value, allow_nan=False))


## @brief Require.
# @param ok Ok.
# @param message Message.
def require(ok, message):
    if not ok:
        raise ValueError(message)


## @brief Handle fingerprint.
# @param path Filesystem path.
# @return Result of fingerprint.
def fingerprint(path):
    return mf.sha(Path(path))


## @brief Rebuild canonical contract from the saved recognizer evidence, not inference.
# @param selection_path Path to the source selection record.
# @param performance_path Path to the performance contract.
# @param research_evidence Research evidence.
# @return Tuple containing the resulting values.
def locked_inputs(selection_path, performance_path, *, research_evidence=None):
    """Rebuild canonical contract from the saved recognizer evidence, not inference."""
    selection_path = Path(selection_path).resolve(strict=True)
    performance_path = Path(performance_path).resolve(strict=True)
    selection = read(selection_path)
    require(selection.get('schema') == 'music.stem-selection/1' and selection.get('confirmed_isolated') is True,
            'Expected confirmed isolated selection')
    route_path = Path(selection['route_manifest']).resolve(strict=True)
    require(fingerprint(route_path) == selection['route_sha256'], 'Route manifest changed')
    route = sw.load_route(route_path)
    require(route['route'] != 'author_stems' or selection.get('confirmed_stem_set') is True, 'Unconfirmed author stem set')
    selected = [s for s in route['sources'] if s['id'] == selection['selected_id']]
    require(len(selected) == 1 and selected[0]['sha256'] == selection['audio']['source_sha256'], 'Selected source mismatch')
    source = Path(selection['recognition_audio']).resolve(strict=True)
    require(fingerprint(source) == selection['audio']['prepared_sha256'], 'Recognition audio changed')
    if research_evidence is None:
        evidence = performance_path.parent / 'recognition'
        report = read(evidence / 'report.json')
        require(report.get('backend') in ('muscriptor', 'basicpitch-cfp') and not report.get('stream_degraded') and not report.get('token_limit_warnings'), 'Recognition rejected or degraded')
        with tempfile.TemporaryDirectory() as tmp:
            reconstructed = Path(tmp) / 'performance.json'
            mf.performance_from_recognition(source, evidence, reconstructed)
            require(read(reconstructed) == read(performance_path), 'Performance does not match canonical recognition evidence')
        recognition_paths = [evidence/'report.json', evidence/'events.json']
    else:
        from a641_research_contract import verify_filtered
        recognition_paths = verify_filtered(source, performance_path, selection, research_evidence)
    original_dir = route_path.parent / 'original'
    original = read(original_dir / 'analysis.json')
    require(original.get('status') == 'complete' and original['audio']['source_sha256'] == route['original']['sha256'], 'Original MER source mismatch')
    prepared = original_dir / original['audio']['prepared_file']
    require(fingerprint(prepared) == original['audio']['prepared_sha256'], 'Original MER audio changed')
    scores = app.read_original_scores(original_dir / 'emotion', fingerprint(prepared))
    require(scores == original['scores'] == route['original_scores'], 'Original MER scores mismatch')
    paths = [selection_path, route_path, performance_path, source,
             original_dir/'analysis.json', prepared, original_dir/'emotion/metadata.json', original_dir/'emotion/summary.csv', original_dir/'emotion/progress.json']
    paths += recognition_paths
    if route.get('source_sum'):
        paths.append(sw.checked(route['source_sum']))
    paths += [sw.checked(s) for s in route['sources']] + [sw.checked(route['original'])]
    return selection, route, source, prepared, original, {str(p): fingerprint(p) for p in paths}


## @brief Verify hashes.
# @param hashes Hashes.
def verify_hashes(hashes):
    for path, expected in hashes.items():
        require(fingerprint(path) == expected, 'Fingerprint changed: ' + path)


## @brief Handle model fingerprints.
# @param metadata Metadata.
# @return Result of model fingerprints.
def model_fingerprints(metadata):
    result = {}
    for identifier, model in metadata['classifier_models'].items():
        for name, asset in model['provenance'].items():
            result[name] = asset['sha256']
    require(set(result) == set(app.MODEL_FILES), 'Unexpected MER model provenance')
    return result


## @brief Compare scores.
# @param original Original.
# @param transformed Transformed.
# @return Result of compare scores.
def compare_scores(original, transformed):
    require(set(original) == set(transformed) == set(app.CLASSIFIERS), 'Missing classifier result')
    rows = []
    for k in app.CLASSIFIERS:
        a, b = original[k], transformed[k]
        dv, da = b['valence'] - a['valence'], b['arousal'] - a['arousal']
        require(all(math.isfinite(x) for x in (dv, da)), 'Invalid MER delta')
        rows.append(dict(classifier_id=k, original_valence=a['valence'], original_arousal=a['arousal'],
                         transformed_valence=b['valence'], transformed_arousal=b['arousal'],
                         delta_valence=dv, delta_arousal=da, delta_magnitude=math.hypot(dv, da),
                         original_windows=a['windows'], transformed_windows=b['windows']))
    return rows


## @brief Match energy over the shared zero-padded clock; preserve extended release.
# @param source Source input.
# @param native_dir Native dir.
# @param output Output destination or result container.
# @param song_reference Song reference.
# @param confirmed_fade Confirmed fade.
# @param protected_frames Protected frames.
# @return Mapping containing the computed records.
def correct(source, native_dir, output, *, song_reference, confirmed_fade=False, protected_frames=None):
    """Match energy over the shared zero-padded clock; preserve extended release."""
    native = native_dir / 'native.wav'
    report = read(native_dir / 'native_report.json')
    require(fingerprint(native) == report['native_sha256'], 'Native render fingerprint mismatch')
    s, sr = sf.read(source, dtype='float64', always_2d=True)
    x, nr = sf.read(native, dtype='float64', always_2d=True)
    require(sr == nr == 44100 and len(x) == report['frames'] and len(x) >= len(s) > 0 and x.shape[1] == 2,
            'Invalid native/source clock')
    require(np.isfinite(s).all() and np.isfinite(x).all(), 'Invalid source/native PCM')
    peak, head = headroom_info(native_dir/'native.log', True)
    require(math.isclose(float(np.max(np.abs(x))), peak*head, rel_tol=1e-6, abs_tol=1e-8), 'Headroom mismatch')
    require(math.isclose(peak, report['peak_before_headroom'], rel_tol=1e-12) and math.isclose(head, report['headroom_gain'], rel_tol=1e-12), 'Headroom report mismatch')
    n = len(s); s = stereo(s)
    active = np.flatnonzero(np.any(s != 0, axis=1))
    require(len(active) > 0 and not np.any(x[:active[0]] != 0), 'Generated sound precedes original leading silence')
    padded = np.pad(s, ((0, len(x)-n), (0,0)))
    x /= head
    gain, db = match_gain(padded, x); x *= gain

    mix, rate = sf.read(song_reference, dtype='float64', always_2d=True)
    require(rate == sr and np.isfinite(mix).all(), 'Invalid original song reference')
    if confirmed_fade and len(mix) != n:
        raise ValueError('Confirmed fade requires aligned original song and stem clocks; review unequal duration')
    aligned = np.pad(stereo(mix), ((0,len(x)-n),(0,0))) if len(mix)==n else None
    y, fade = terminal_fade(padded, x, song_reference=aligned, confirmed_fade=confirmed_fade,
                            detection_frames=n)
    require(np.isfinite(y).all() and len(y) == len(x), 'Invalid corrected signal')
    pre_cut_rms = rms(y)
    y, tail = trim_terminal(y, sr, min(len(y), max(n, len(mix), protected_frames or 0)))
    require(not output.exists(), 'Corrected output already exists')
    sf.write(output, y, sr, subtype='FLOAT')
    return dict(source_sha256=fingerprint(source), native_sha256=fingerprint(native), output_sha256=fingerprint(output),
                source_frames=n, render_frames=len(y), extended_frames=len(y)-n, leading_silence_frames=int(active[0]),
                gain_reference='common zero-padded timeline; all natural tail energy included', required_gain_db=db,
                source_rms_on_common_clock=rms(padded), corrected_rms_before_fade=rms(x), corrected_rms=rms(y),
                peak=float(np.max(np.abs(y))), fade=fade, terminal_tail=tail, corrected_rms_before_tail_cut=pre_cut_rms)


## @brief Handle plan hashes.
# @param plan Plan.
# @return Result of plan hashes.
def plan_hashes(plan):
    hashes = {}
    for view in plan.get('passes', []):
        hashes.update(view['asset_sha256'])
        hashes[view['zones']] = view['zones_sha256']
        hashes[view['provenance']] = view['provenance_sha256']
    return hashes


## @brief Handle result hashes.
# @param folder Folder.
# @return Mapping containing the computed records.
def result_hashes(folder):
    return {str(p.relative_to(folder)): fingerprint(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'result.json'}


## @brief Handle verified result.
# @param folder Folder.
# @param identity Identity.
# @return Result of verified result.
def verified_result(folder, identity):
    path = folder/'result.json'
    if not path.is_file():
        return None
    report = read(path)
    if report.get('status') not in ('complete','rejected'):
        return None
    require(report['identity'] == identity, 'Completed job identity changed: ' + str(folder))
    require(report['artifacts'] == result_hashes(folder), 'Completed job artifacts changed or missing: ' + str(folder))
    return report


## @brief Run set.
# @param selection_path Path to the source selection record.
# @param performance_path Path to the performance contract.
# @param renderer Native renderer executable or renderer interface.
# @param output Output destination or result container.
# @param instruments Instruments.
# @param settings Settings for the operation.
# @param models Directory or collection of classifier models.
# @param mer_python Python interpreter for the emotion-analysis environment.
# @param include_optional Include optional.
# @param steelpan_proxy Steelpan proxy.
# @param confirmed_fade Confirmed fade.
# @param retry_failed Retry failed.
# @param root Project or workspace root directory.
# @param registry Instrument registry.
# @param piano_natural Piano natural.
# @param piano_release_ms Piano release ms (milliseconds).
# @param research_evidence Research evidence.
# @param mer_guard Mer guard.
# @return Mapping containing the computed records.
def run_set(selection_path, performance_path, renderer, output, instruments, *, settings=None,
            models=None, mer_python=None, include_optional=False, steelpan_proxy=False, confirmed_fade=False,
            retry_failed=False, root=ir.ROOT, registry=ir.CONFIG, piano_natural=False, piano_release_ms=None, research_evidence=None, mer_guard=None):
    settings = app.load_settings() if settings is None else app.validate_settings(settings)
    selection, route, source, prepared, original, inputs = locked_inputs(selection_path, performance_path, research_evidence=research_evidence)
    renderer = Path(renderer).resolve(strict=True); registry = Path(registry).resolve(strict=True)
    models = app.installed_path(models or settings['emotion']['models'])
    interpreter = app.installed_path(mer_python or settings['emotion']['python'])
    app.validate_models(models)
    require(interpreter.is_file(), 'MER interpreter missing')
    original_meta = read(Path(selection['route_manifest']).parent/'original/emotion/metadata.json')
    model_hashes = {name: fingerprint(models/name) for name in app.MODEL_FILES}
    require(model_fingerprints(original_meta) == model_hashes, 'Current MER models differ from original evaluation')
    require(original['settings']['emotion']['classifiers'] == settings['emotion']['classifiers'], 'Classifier policy changed')
    require(original['settings']['audio']['sample_rate'] == settings['audio']['sample_rate'], 'MER audio clock changed')
    ppath = Path(performance_path).resolve(); perf = read(ppath)
    output = Path(output).resolve(); sw.outside(output, Path(route['input_root']))
    require(instruments and len(set(instruments)) == len(instruments) and all(re.fullmatch('[a-z0-9_]+', i) for i in instruments), 'Invalid or duplicate instrument IDs')
    compatibility = normalized(ir.compatibility(ppath, root, registry, include_optional=include_optional, steelpan_proxy=steelpan_proxy,piano_natural=piano_natural,piano_release_ms=piano_release_ms))
    plans = {p['id']:p for p in compatibility['instruments']}
    require(all(i in plans for i in instruments), 'Unknown instrument ID')

    for name in ('swap_workflow.py','instrument_registry.py','music_functions.py','stem_workflow.py','application.py','emotion_pipeline.py','emotion_classifiers.py','mer_compare.py','workflow_functions.py','instrument_replacement/amplitude.py','instrument_replacement/decay_policy.json','instrument_replacement/terminal_tail.py'):
        path = app.ROOT/'scripts'/name; inputs[str(path)] = fingerprint(path)
    inputs[str(renderer)] = fingerprint(renderer); inputs[str(registry)] = fingerprint(registry)
    for name, digest in model_hashes.items(): inputs[str(models/name)] = digest
    for instrument in instruments: inputs.update(plan_hashes(plans[instrument]))
    identity = dict(schema='music.swap-set/1', inputs=inputs, instruments=list(instruments), settings=settings,
                    models=str(models), mer_python=str(interpreter), include_optional=include_optional,
                    steelpan_proxy=steelpan_proxy, confirmed_song_fade=confirmed_fade,
                    selection=str(Path(selection_path).resolve()), performance=str(ppath), source_id=selection['selected_id'],
                    composition_sha256=route['original']['sha256'], route=route['route'], piano_natural=piano_natural,piano_release_ms=piano_release_ms,comparison_policy='full output with -55 dBFS terminal cutoff plus original-duration sensitivity; independent mean scores')
    if research_evidence is not None:
        annotation = read(research_evidence)['annotation']
        require(instruments == [annotation['instrument']], 'Research authorization is for one pairing')
        identity['research_annotation'] = annotation
    output.mkdir(parents=True, exist_ok=True)

    import fcntl
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = output/'run.json'
        if manifest.exists():
            require(read(manifest) == identity, 'Run identity changed; use a new output directory')
            require(read(output/'compatibility.json') == compatibility, 'Compatibility changed; use a new output directory')
        else:
            require(not any(p.name!='run.lock' for p in output.iterdir()), 'Refuse to use unrelated output directory')
            app.write_json(output/'compatibility.json', compatibility)
            app.write_json(manifest, identity)
        results = []
        ## @brief Handle persist.
        def persist():
            app.write_json(output/'summary.json', dict(schema='music.swap-set-summary/1', results=results))
            rows = [dict(instrument=r['instrument'], composition_sha256=identity['composition_sha256'], source_id=identity['source_id'], **row) for r in results if r['status']=='complete' for row in r['scores']]
            cols = ['instrument','composition_sha256','source_id','classifier_id','original_valence','original_arousal','transformed_valence','transformed_arousal','delta_valence','delta_arousal','delta_magnitude','original_windows','transformed_windows']
            tmp = output/'scores.csv.tmp'
            with tmp.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=cols); writer.writeheader(); writer.writerows(rows)
            tmp.replace(output/'scores.csv')
            matched = [dict(instrument=r['instrument'], composition_sha256=identity['composition_sha256'], source_id=identity['source_id'], **row) for r in results if r['status']=='complete' for row in r['matched_scores']]
            tmp = output/'matched_scores.csv.tmp'
            with tmp.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=cols); writer.writeheader(); writer.writerows(matched)
            tmp.replace(output/'matched_scores.csv')
        for instrument in instruments:
            verify_hashes(inputs)
            plan = plans[instrument]
            job = output/instrument; job.mkdir(exist_ok=True)
            attempts = sorted(job.glob('attempt_*'))
            job_id = dict(instrument=instrument, run_sha256=fingerprint(manifest), plan=plan)
            done = [r for a in attempts for r in [verified_result(a, job_id)] if r is not None]
            if done:
                require(len(done)==1, 'Duplicate terminal attempts')
                results.append(done[0]); persist(); print(instrument+': verified checkpoint',flush=True); continue
            if attempts and not retry_failed:
                last = attempts[-1]/'result.json'
                previous = read(last) if last.exists() else dict(instrument=instrument,status='interrupted',attempt=str(attempts[-1]))
                if previous['status']=='running': previous=dict(previous,status='interrupted')
                results.append(previous)
                persist(); continue
            folder = job/('attempt_%04d'%(len(attempts)+1)); folder.mkdir()
            result = dict(instrument=instrument, identity=job_id, attempt=str(folder), status='running', stage='screen')
            if research_evidence is not None: result['research_annotation'] = annotation
            app.write_json(folder/'result.json',result)
            try:
                if plan['status'] != 'compatible':
                    result.update(status='rejected', reasons=plan['reasons'])
                else:
                    for stage in ('native','correction','reintegration','emotion'):
                        result['stage']=stage; app.write_json(folder/'result.json',result)
                        print(instrument+': '+stage,flush=True)
                        if stage=='native':
                            native=ir.render_candidate(ppath,instrument,renderer,folder/'native',root=root,config=registry,include_optional=include_optional,steelpan_proxy=steelpan_proxy,piano_natural=piano_natural,piano_release_ms=piano_release_ms)
                            require(normalized(native['plan'])==plan and native['performance_sha256']==inputs[str(ppath)] and native['renderer_sha256']==inputs[str(renderer)], 'Native plan or renderer changed')
                        elif stage=='correction':
                            result['correction']=correct(source,folder/'native',folder/'replacement.wav',song_reference=prepared,confirmed_fade=confirmed_fade,protected_frames=max(math.ceil(s['duration_seconds']*44100) for s in route['sources']))
                            app.write_json(folder/'correction.json',result['correction'])
                        elif stage=='reintegration':
                            mix=sw.reintegrate(selection_path,folder/'replacement.wav',folder/'mix',write_json=app.write_json,timeout=settings['audio']['decode_timeout_seconds'])
                            result['mix']=mix['transformed']; result['reintegration_bypassed']=mix['reintegration_bypassed']
                            result['mix_above_full_scale']=bool(mix['transformed'].get('above_full_scale',result['correction']['peak']>1))

                            require(math.isfinite(result['correction']['peak']), 'Invalid replacement peak')
                        else:
                            with (mer_guard if mer_guard is not None else nullcontext()):
                                transformed=sw.checked(mix['transformed'])
                                analysis=app.analyze_original(transformed,folder/'transformed_analysis',settings=settings,mer_python=interpreter,models=models)
                                meta=read(folder/'transformed_analysis/emotion/metadata.json')
                                require(meta['classifier_models']==original_meta['classifier_models'], 'MER model metadata differs from original')
                                result['scores']=compare_scores(original['scores'],analysis['scores'])
                                result['transformed_analysis_sha256']=fingerprint(folder/'transformed_analysis/analysis.json')
                                result['original_duration_seconds']=original['audio']['duration_seconds'];result['transformed_duration_seconds']=analysis['audio']['duration_seconds']

                                full_prepared=folder/'transformed_analysis'/analysis['audio']['prepared_file']
                                original_frames=original['audio']['frames']; full_frames=analysis['audio']['frames']
                                result['matched_duration']=dict(original_frames=original_frames,full_frames=full_frames,
                                    cropped_frames=max(0,full_frames-original_frames),zero_padded_frames=max(0,original_frames-full_frames),sample_rate=44100)
                                if full_frames==original_frames:
                                    result['matched_scores']=result['scores'];result['matched_duration']['reused_full_analysis']=True
                                else:
                                    matched_path=folder/'matched_duration_input.wav'
                                    pcm,rate=sf.read(full_prepared,dtype='float32',always_2d=True)
                                    require(rate==44100 and len(pcm)==full_frames,'Invalid prepared transformed clock')
                                    pcm=pcm[:original_frames]
                                    if len(pcm)<original_frames: pcm=np.pad(pcm,((0,original_frames-len(pcm)),(0,0)))
                                    sf.write(matched_path,pcm,rate,subtype='FLOAT')
                                    matched=app.analyze_original(matched_path,folder/'matched_analysis',settings=settings,mer_python=interpreter,models=models)
                                    require(read(folder/'matched_analysis/emotion/metadata.json')['classifier_models']==original_meta['classifier_models'],'Matched MER model metadata differs')
                                    require(matched['audio']['frames']==original_frames,'Matched analysis clock mismatch')
                                    result['matched_scores']=compare_scores(original['scores'],matched['scores'])
                                    result['matched_duration']['reused_full_analysis']=False
                                    result['matched_duration']['analysis_sha256']=fingerprint(folder/'matched_analysis/analysis.json')
                                result['cross_classifier_delta_agreement']={axis: np.sign(result['scores'][0]['delta_'+axis])==np.sign(result['scores'][1]['delta_'+axis]) for axis in ('valence','arousal')}
                                result['cross_classifier_delta_agreement']={k:bool(v) for k,v in result['cross_classifier_delta_agreement'].items()}
                    result.update(status='complete',stage='complete')
                verify_hashes(inputs)
                result['artifacts']=result_hashes(folder)
                app.write_json(folder/'result.json',result)
            except BaseException as exc:
                result.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed', error=f'{type(exc).__name__}: {exc}')
                app.write_json(folder/'result.json',result)
                if not isinstance(exc,Exception): raise
            results.append(result); persist()
        return dict(output=str(output), statuses={r['instrument']:r['status'] for r in results})


## @brief Execute the command-line entry point.
# @param argv Command-line arguments.
# @return Process exit status.
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection',type=Path);parser.add_argument('performance',type=Path)
    parser.add_argument('renderer',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--instrument',action='append',required=True)
    parser.add_argument('--config',type=Path,default=app.CONFIG);parser.add_argument('--registry',type=Path,default=ir.CONFIG)
    parser.add_argument('--models',type=Path);parser.add_argument('--mer-python',type=Path)
    parser.add_argument('--include-optional',action='store_true');parser.add_argument('--steelpan-rms-proxy',action='store_true')
    parser.add_argument('--confirmed-song-fade',action='store_true');parser.add_argument('--retry-failed',action='store_true')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--piano-natural',action='store_true')
    group.add_argument('--piano-release-ms',type=int,choices=(90,250,500))
    a=parser.parse_args(argv)
    try:
        result=run_set(a.selection,a.performance,a.renderer,a.output,a.instrument,settings=app.load_settings(a.config),models=a.models,mer_python=a.mer_python,include_optional=a.include_optional,steelpan_proxy=a.steelpan_rms_proxy,confirmed_fade=a.confirmed_song_fade,retry_failed=a.retry_failed,registry=a.registry,piano_natural=a.piano_natural,piano_release_ms=a.piano_release_ms)
        print(json.dumps(result,indent=2));return 0 if all(s in ('complete','rejected') for s in result['statuses'].values()) else 1
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        print('ERROR: '+str(exc),file=sys.stderr);return 1

if __name__=='__main__': raise SystemExit(main())
