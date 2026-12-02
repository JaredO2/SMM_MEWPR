"""Reusable recognition, rendering, replacement, separation, and MER functions."""
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'instrument_replacement'

## @brief Compute the SHA-256 fingerprint of a file.
# @param path Filesystem path.
# @return Hexadecimal SHA-256 digest.
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

## @brief Validate.
# @param p Path or input value.
# @return Result of validate.
def validate(p):
 ## @brief Handle need.
 # @param ok Ok.
 # @param msg Msg.
 def need(ok,msg):
  if not ok:raise ValueError(msg)
 need(p.get('schema')=='music.performance/1','unsupported performance schema')
 c=p['clock'];need(all(type(c[k]) is int and c[k]>0 for k in ('sample_rate','source_frames','legacy_frame_samples')),'invalid clock')
 need(p['pitch']=={'reference_a4_hz':440.0,'temperament':'12-TET'},'unsupported tuning')
 need(p['dynamics']=={'kind':'per_event_target_rms_dbfs','continuous_controls':None},'continuous controls require an explicit supported engine')
 need(isinstance(p['performance_id'],str) and bool(p['performance_id']),'invalid performance id')
 for item in [p['source']['sha256'],p['provenance']['legacy_plan_sha256']]:need(bool(re.fullmatch('[0-9a-f]{64}',item)),'invalid source/plan provenance')
 ids=set()
 for index,e in enumerate(p['events']):
  need(isinstance(e['id'],str) and '\t' not in e['id'] and '\n' not in e['id'] and e['id'] not in ids,'invalid event id');ids.add(e['id'])
  need(type(e['midi']) is int and 0<=e['midi']<=127,'invalid pitch')
  a,b=e['start_sample'],e['end_sample'];need(type(a) is int and type(b) is int and 0<=a<b and a<c['source_frames'],'invalid interval')
  need(math.isfinite(float(e['target_rms_dbfs'])),'invalid target RMS')
  if 'legacy' in e:
   legacy=e['legacy'];match=re.fullmatch(r'voice_([A-G])(s?)(-?\d+)\.wav',legacy.get('stem',''))
   need(match is not None,'bad legacy pitch stem')
   midi=12*(int(match.group(3))+1)+{'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[match.group(1)]+bool(match.group(2))
   need(midi==e['midi'] and int(legacy['row_index'])==index,'legacy identity mismatch')
   need(int(legacy['start_frame'])*c['legacy_frame_samples']==a and int(legacy['end_frame'])*c['legacy_frame_samples']==b,'legacy timing mismatch')
   need(float(legacy['target_rms_db'])==e['target_rms_dbfs'],'legacy dynamics mismatch')
 return p

## @brief Handle native path.
# @param path Filesystem path.
# @param exe Exe.
# @return Result of native path.
def native_path(path, exe):
 if os.name != 'nt' and exe.suffix.lower() == '.exe':
  return subprocess.check_output(['wslpath','-w',str(path.resolve())],text=True).strip()
 return str(path.resolve())

## @brief Render performance.
# @param performance Performance contract or performance data.
# @param zones Sample zone map or zone map path.
# @param exe Exe.
# @param out Output destination.
# @param instrument_id Instrument id.
# @param preset_id Preset id.
# @param asset_provenance Asset provenance.
# @param tail_mode Tail mode.
# @param minimum_ms Minimum ms (milliseconds).
# @param require_headroom Require headroom.
# @param native_log Native log.
# @return Result of render performance.
def render_performance(performance:Path,zones:Path,exe:Path,out:Path,instrument_id:str,preset_id:str,asset_provenance=None,*,tail_mode='legacy',minimum_ms=0,require_headroom=False,native_log=None):
 if tail_mode not in ('legacy','natural_decay','minimum_ring','damper_proxy'):raise ValueError('invalid tail mode')
 if type(minimum_ms) is not int or not 0<=minimum_ms<=10000 or (tail_mode!='minimum_ring' and minimum_ms):raise ValueError('invalid minimum ring duration')
 diagnostics=out.with_name(out.name+'.tails.tsv')
 report=out.with_name(out.name+'.report.json')
 for path in (out,report,diagnostics,native_log):
  if path is not None and path.exists():raise FileExistsError(f'output exists: {path}')
 p=validate(json.loads(performance.read_text(encoding='utf-8')))
 if not zones.is_file() or not exe.is_file():raise FileNotFoundError('missing zone manifest or native renderer executable')
 with tempfile.TemporaryDirectory(prefix='m321a_',dir=str(out.resolve().parent)) as tmp:
  job=Path(tmp)/'job.tsv';c=p['clock']
  with job.open('w',encoding='utf-8',newline='\n') as f:
   f.write('\t'.join([p['performance_id'],str(c['sample_rate']),str(c['source_frames']),p['source']['sha256'],p['provenance']['legacy_plan_sha256']])+'\n')
   for index,e in enumerate(p['events']):
    f.write('\t'.join([e['id'],str(e['midi']),str(e['start_sample']),str(e['end_sample']),repr(float(e['target_rms_dbfs']))])+'\n')
  cmd=[str(exe.resolve()),native_path(zones,exe),native_path(job,exe),instrument_id,preset_id,native_path(out,exe)]
  if tail_mode!='legacy':
   cmd.extend(['minimum_ring' if tail_mode=='damper_proxy' else tail_mode,str(minimum_ms),native_path(diagnostics,exe)])
  result=subprocess.run(cmd,capture_output=True,text=True,check=False)
  if native_log is not None:native_log.write_text(result.stdout+result.stderr,encoding='utf-8')
  if result.returncode:raise RuntimeError(f'Native renderer failed with {result.returncode}: {result.stderr.strip()}')
  rows=[line.split('\t') for line in result.stdout.splitlines() if line.startswith('RENDER_OK\t')]
  if len(rows)!=1 or len(rows[0])!=6:raise RuntimeError('unexpected native renderer output: '+result.stdout)
  cells=rows[0]
  if int(cells[1])!=len(p['events']) or int(cells[2])!=c['sample_rate'] or int(cells[4])!=c['source_frames'] or int(cells[3])!=2:raise ValueError('native renderer clock mismatch')
  headroom=[line.split('\t') for line in result.stdout.splitlines() if line.startswith('HEADROOM\t')]
  peak,gain=None,1.0
  if headroom:
   if len(headroom)!=1 or len(headroom[0])!=3:raise ValueError('invalid headroom record')
   peak,gain=map(float,headroom[0][1:])
   if not math.isfinite(peak) or peak<0 or not math.isfinite(gain) or not 0<gain<=1 or not math.isclose(gain,0.966/peak if peak>1 else 1.,rel_tol=1e-12):raise ValueError('invalid native headroom')
  elif require_headroom or tail_mode!='legacy':raise ValueError('missing native headroom record')
  info={'schema':'music.render-report/1','backend_id':'m321.multisample','backend_version':'0.3-i332b2b-experimental' if headroom else '0.1-experimental','performance_id':p['performance_id'],
        'performance_sha256':sha(performance),'instrument_id':instrument_id,'preset_id':preset_id,'zone_manifest_sha256':sha(zones),
        'asset_sha256':cells[5],'output_sha256':sha(out),'sample_rate':c['sample_rate'],'source_frames':c['source_frames'],
        'channels':int(cells[3]),'event_count':len(p['events']), 'source_tail_events_cropped':sum(e['end_sample']>c['source_frames'] for e in p['events']),
        'unsupported_continuous_controls':'rejected','output_gain':gain,'native_peak_before_headroom':peak,'tail_mode':tail_mode,'minimum_ring_ms':minimum_ms,'tail_diagnostics_sha256':sha(diagnostics) if tail_mode!='legacy' else None,'output_file':out.name,
        'asset_provenance_sha256':sha(asset_provenance) if asset_provenance else None,
        'sample_bank_provenance':'synthetic test bank or user-provided asset manifest'}
  report.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8');return info


## @brief Handle tail policy.
# @param zones Sample zone map or zone map path.
# @param family Family.
# @param mode Mode.
# @param minimum_ms Minimum ms (milliseconds).
# @return Tuple containing the resulting values.
def tail_policy(zones, family, mode, minimum_ms):
    profiles = json.loads((HERE / 'decay_policy.json').read_text())['profiles']
    with zones.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    if not rows:
        raise ValueError('Empty zone manifest')
    looped = any(int(r[k]) >= 0 for r in rows for k in ('loop_start', 'loop_end') if r[k] != '-')
    profile = profiles.get(family, {})
    if mode == 'auto':
        mode = 'legacy' if looped else profile.get('default', 'legacy')
    if looped and mode != 'legacy':
        raise ValueError('Natural-tail modes require nonlooping zones')
    if mode == 'minimum_ring':
        if minimum_ms is None:
            minimum_ms = profile.get('minimum_ring_ms')
        if minimum_ms is None or not 1 <= minimum_ms <= 10000:
            raise ValueError('Specify a valid minimum ring duration for this bank')
    elif minimum_ms is not None:
        raise ValueError('Minimum ring duration requires minimum_ring mode')
    return mode, minimum_ms or 0


## @brief Handle performance from recognition.
# @param source Source input.
# @param recognition Recognition.
# @param output Output destination or result container.
# @return Result of performance from recognition.
def performance_from_recognition(source, recognition, output):
    from instrument_replacement.amplitude import guided_events
    from instrument_replacement.native_helpers import info, write
    from instrument_replacement.recognize import canonical
    report = json.loads((recognition / 'report.json').read_text())
    events_path = recognition / 'events.json'
    n = info(source)
    if (report['source_sha256'] != sha(source) or report['source_frames'] != n or
            report['sample_rate'] != 44100 or report['events_sha256'] != sha(events_path)):
        raise ValueError('Recognition provenance or clock mismatch')
    rows = json.loads(events_path.read_text())
    if not rows or report['events'] != len(rows):
        raise ValueError('Empty or inconsistent recognition result')
    verified, diagnostics = canonical(rows, n)
    if diagnostics != {'exact_duplicates': 0, 'boundary_events': 0} or len(verified) != len(rows):
        raise ValueError('Noncanonical recognition events')
    for a, b in zip(rows, verified):
        if any(a[k] != b[k] for k in ('id', 'midi', 'start', 'end', 'start_sample', 'end_sample')):
            raise ValueError('Recognition event identity or clock mismatch')
    guided = guided_events(source, verified)
    if any(not math.isclose(a['target_rms_dbfs'], b['target_rms_dbfs'], abs_tol=1e-8) for a, b in zip(rows, guided)):
        raise ValueError('Recognition guidance mismatch')
    p = {'schema': 'music.performance/1', 'performance_id': 'instrument-replacement-' + sha(events_path)[:16],
         'clock': {'sample_rate': 44100, 'source_frames': n, 'legacy_frame_samples': 1},
         'pitch': {'reference_a4_hz': 440.0, 'temperament': '12-TET'},
         'dynamics': {'kind': 'per_event_target_rms_dbfs', 'continuous_controls': None},
         'source': {'sha256': report['source_sha256']},
         'provenance': {'legacy_plan_sha256': sha(events_path), 'recognition_backend': report['backend']},
         'events': [{k: row[k] for k in ('id', 'midi', 'start_sample', 'end_sample', 'target_rms_dbfs')} for row in guided]}
    write(output, p)
    return report


## @brief Handle mix outputs.
# @param source Source input.
# @param replacement Replacement.
# @param accompaniment Accompaniment.
# @param out Output destination.
# @return Mapping containing the computed records.
def mix_outputs(source, replacement, accompaniment, out):
    import numpy as np
    import soundfile as sf
    from instrument_replacement.native_helpers import info, stereo
    n = info(source)
    if len(set(accompaniment)) != len(accompaniment) or source in accompaniment:
        raise ValueError('Duplicate accompaniment or selected source stem')
    for path in accompaniment:
        if info(path) != n:
            raise ValueError('Accompaniment clock mismatch: ' + str(path))
    original = stereo(sf.read(source, dtype='float64', always_2d=True)[0])
    transformed = stereo(sf.read(replacement, dtype='float64', always_2d=True)[0])
    for path in accompaniment:
        x = stereo(sf.read(path, dtype='float64', always_2d=True)[0])
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite accompaniment PCM')
        original += x
        transformed += x
    if not np.isfinite(original).all() or not np.isfinite(transformed).all():
        raise ValueError('Nonfinite mixture')
    peak = max(float(np.abs(original).max()), float(np.abs(transformed).max()))
    common_gain = min(1., .966 / peak) if peak else 1.
    for name, x in [('original_mix', original), ('replacement_mix', transformed)]:
        sf.write(out / (name + '.wav'), x, 44100, subtype='FLOAT')
        sf.write(out / (name + '_listening.wav'), x * common_gain, 44100, subtype='FLOAT')
    return {'accompaniment': [{'path': str(p), 'sha256': sha(p)} for p in accompaniment],
            'common_listening_gain': common_gain, 'technical_peak': peak,
            'outputs': {p.name: sha(p) for p in out.glob('*mix*.wav')}}


## @brief Run the selected recognizer in its configured environment.
# @param source Source input.
# @param output Output destination or result container.
# @param backend Backend.
# @param bp_exe Bp exe.
# @param bp_model Bp model.
# @return Result of recognize stem.
def recognize_stem(source, output, *, backend='muscriptor', bp_exe=None, bp_model=None):
    """Run the selected recognizer in its configured environment."""
    if backend not in ('muscriptor', 'basicpitch-cfp'):
        raise ValueError('Unknown recognition backend')
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    cmd = ['bash', str(HERE / 'recognize.sh'), str(source), str(output), '--backend', backend]
    if backend == 'basicpitch-cfp':
        if bp_exe is None or bp_model is None:
            raise ValueError('Basic Pitch + CFP requires explicit executable and model paths')
        cmd += ['--bp-exe', str(Path(bp_exe).resolve(strict=True)), '--bp-model', str(Path(bp_model).resolve(strict=True))]
    subprocess.run(cmd, check=True)
    return json.loads((output / 'report.json').read_text())


## @brief Apply source-guided gain and optional terminal fade correction.
# @param source Source input.
# @param native Native.
# @param native_log Native log.
# @param output Output destination or result container.
# @param report Report.
# @param song_reference Song reference.
# @param confirmed_song_fade Confirmed song fade.
# @return Result of correct render.
def correct_render(source, native, native_log, output, report, *, song_reference=None, confirmed_song_fade=False):
    """Apply source-guided gain and optional terminal fade correction."""
    if confirmed_song_fade and song_reference is None:
        raise ValueError('Confirmed song fade requires a song reference')
    cmd = [sys.executable, str(HERE / 'correct_render.py'), str(source), str(native), str(native_log),
           str(output), '--report', str(report)]
    if song_reference is not None:
        cmd += ['--song-reference', str(Path(song_reference).resolve(strict=True))]
    if confirmed_song_fade:
        cmd += ['--confirmed-song-fade']
    subprocess.run(cmd, check=True)
    return json.loads(Path(report).read_text())


## @brief Recognize, render, correct, and mix one aligned instrument stem.
# @param source Source input.
# @param out Output destination.
# @param zones Sample zone map or zone map path.
# @param renderer Native renderer executable or renderer interface.
# @param instrument_id Instrument id.
# @param family Family.
# @param preset_id Preset id.
# @param backend Backend.
# @param bp_exe Bp exe.
# @param bp_model Bp model.
# @param tail_mode Tail mode.
# @param minimum_ms Minimum ms (milliseconds).
# @param asset_provenance Asset provenance.
# @param song_reference Song reference.
# @param confirmed_song_fade Confirmed song fade.
# @param accompaniment Accompaniment.
# @return Result of replace instrument.
def replace_instrument(source, out, *, zones, renderer, instrument_id, family, preset_id='default',
                       backend='muscriptor', bp_exe=None, bp_model=None, tail_mode='auto', minimum_ms=None,
                       asset_provenance=None, song_reference=None, confirmed_song_fade=False, accompaniment=()):
    """Recognize, render, correct, and mix one aligned instrument stem."""
    from instrument_replacement.native_helpers import info, write
    source, zones, exe = (Path(x).resolve(strict=True) for x in (source, zones, renderer))
    if confirmed_song_fade and not song_reference:
        raise ValueError('Confirmed song fade requires a song reference')
    if backend not in ('muscriptor', 'basicpitch-cfp'):
        raise ValueError('Unknown recognition backend')
    if backend == 'basicpitch-cfp' and (not bp_exe or not bp_model):
        raise ValueError('Basic Pitch + CFP requires explicit executable and model paths')
    if family not in ('piano', 'marimba', 'vibraphone', 'nylon_guitar', 'steel_guitar', 'handpan', 'steelpan', 'other'):
        raise ValueError('Unknown instrument family')
    if tail_mode not in ('auto', 'legacy', 'natural_decay', 'damper_proxy', 'minimum_ring'):
        raise ValueError('Unknown tail mode')
    n = info(source)
    if n <= 0:
        raise ValueError('Empty source')
    accompaniment = [Path(x).resolve(strict=True) for x in accompaniment]
    if len(set(accompaniment)) != len(accompaniment) or source in accompaniment or any(info(x) != n for x in accompaniment):
        raise ValueError('Invalid accompaniment selection or clock')
    if song_reference and info(song_reference) != n:
        raise ValueError('Original song clock mismatch')
    if asset_provenance is not None:
        asset_provenance = Path(asset_provenance).resolve(strict=True)
    mode, minimum = tail_policy(zones, family, tail_mode, minimum_ms)
    version = subprocess.check_output([str(exe), '--renderer-version'], text=True).strip()
    if version != 'i332b2b-headroom-progress-v1':
        raise ValueError('Rebuild the integrated native renderer')
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=False)
    recognition = out / 'recognition'
    recognize_stem(source, recognition, backend=backend, bp_exe=bp_exe, bp_model=bp_model)
    report = performance_from_recognition(source, recognition, out / 'performance.json')
    if report['backend'] != backend:
        raise ValueError('Recognition backend mismatch')
    native = render_performance(out / 'performance.json', zones, exe, out / 'native.wav', instrument_id, preset_id,
                                asset_provenance, tail_mode=mode, minimum_ms=minimum, require_headroom=True, native_log=out / 'native.log')
    amplitude = correct_render(source, out / 'native.wav', out / 'native.log', out / 'replacement.wav',
                               out / 'amplitude_report.json', song_reference=song_reference, confirmed_song_fade=confirmed_song_fade)
    mix = mix_outputs(source, out / 'replacement.wav', accompaniment, out) if accompaniment else None
    result = {'schema': 'music.instrument-replacement/1', 'source_sha256': sha(source),
              'recognition': report, 'renderer_sha256': sha(exe), 'native': native, 'amplitude': amplitude, 'mix': mix}
    write(out / 'replacement_report.json', result)
    return result


## @brief Run optional six-source Demucs separation with float output.
# @param source Source input.
# @param output Output destination or result container.
# @param python Python.
# @param device Device.
# @param shifts Shifts.
# @param timeout Maximum execution time.
# @param log Log destination.
# @return Result of separate stems.
def separate_stems(source, output, *, python=sys.executable, device='cpu', shifts=0, timeout=None, log=None):
    """Run optional six-source Demucs separation with float output."""
    source = Path(source).resolve(strict=True)
    if not source.is_file():
        raise ValueError('Expected an audio file')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(str(output))
    if device not in ('cpu', 'cuda') or type(shifts) is not int or shifts < 0:
        raise ValueError('Invalid Demucs device or shift count')
    command = [str(python), '-m', 'demucs', '-n', 'htdemucs_6s', '--float32', '--clip-mode', 'rescale',
               '--shifts', str(shifts), '-d', device, '-o', str(output), str(source)]
    fingerprint = sha(source)
    output.mkdir(parents=True, exist_ok=False)
    if log is None:
        subprocess.run(command, check=True, timeout=timeout)
    else:
        with Path(log).open('x', encoding='utf-8') as stream:
            subprocess.run(command, check=True, timeout=timeout, stdout=stream, stderr=subprocess.STDOUT)
    paths = {name: output / 'htdemucs_6s' / source.stem / (name + '.wav')
             for name in ('bass', 'drums', 'guitar', 'other', 'piano', 'vocals')}
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError('Demucs did not produce all six stems')
    if sha(source) != fingerprint:
        raise ValueError('Source changed during separation')
    provenance = {'schema': 'music.demucs-separation/1', 'source_sha256': fingerprint,
                  'command': command, 'outputs': {name: {'path': str(path), 'sha256': sha(path)} for name, path in paths.items()}}
    (output / 'separation_report.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    return paths


## @brief Evaluate aligned original and transformed mixes using the existing MER registry.
# @param reference Reference.
# @param candidates Candidates.
# @param output Output destination or result container.
# @param models Directory or collection of classifier models.
# @param classifiers Classifiers.
# @param python Python.
# @return Result of evaluate emotion.
def evaluate_emotion(reference, candidates, output, *, models=None, classifiers=(), python=None):
    """Evaluate aligned original and transformed mixes using the existing MER registry."""
    reference = Path(reference).resolve(strict=True)
    candidates = list(candidates)
    if not candidates:
        raise ValueError('At least one named candidate is required')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(str(output))
    if python is None:
        cmd = ['bash', str(HERE.parent / 'run_mer_wsl.sh')]
    else:
        cmd = [str(python), str(HERE.parent / 'mer_compare.py')]
    cmd += ['--reference', str(reference), '--output', str(output)]
    for name, path in candidates:
        if not name or '=' in name:
            raise ValueError('Invalid candidate name')
        cmd += ['--candidate', f'{name}={Path(path).resolve(strict=True)}']
    if models is not None:
        cmd += ['--models', str(Path(models).resolve(strict=True))]
    for classifier in classifiers:
        cmd += ['--classifier', classifier]
    cmd += ['--ensemble', 'none']
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', TF_NUM_INTRAOP_THREADS='1',
               TF_NUM_INTEROP_THREADS='1')
    subprocess.run(cmd, check=True, env=env)
    return output
