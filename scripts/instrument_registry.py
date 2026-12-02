"""Instrument asset verification, performance screening and render-pass planning."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from music_functions import sha, validate, tail_policy, render_performance

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config' / 'instrument_registry.json'
FIELDS = ['min_midi', 'max_midi', 'root_midi', 'wav', 'release_ms', 'loop_start', 'loop_end']


## @brief Read json.
# @param path Filesystem path.
# @return Result of read json.
def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


## @brief Require.
# @param ok Ok.
# @param message Message.
def require(ok, message):
    if not ok:
        raise ValueError(message)


## @brief Handle relative.
# @param root Project or workspace root directory.
# @param name Name or identifier.
# @return Result of relative.
def relative(root, name):
    path = (root / name).resolve()
    require(not Path(name).is_absolute(), 'Expected a relative asset path')
    path.relative_to(root.resolve())
    return path


## @brief Load registry.
# @param path Filesystem path.
# @return Result of load registry.
def load_registry(path=CONFIG):
    data = read_json(path)
    require(data['schema'] == 'music.instrument-registry/1', 'Invalid registry schema')
    ids = [e['id'] for e in data['instruments']]
    require(len(ids) == len(set(ids)), 'Duplicate registry IDs')
    return data['instruments']


## @brief Check the RIFF encoding supported by the native renderer.
# @param path Filesystem path.
# @return Mapping containing the computed records.
def wav_info(path):
    """Check the RIFF encoding supported by the native renderer."""
    with path.open('rb') as stream:
        header = stream.read(12)
        require(len(header) == 12 and header[:4] == b'RIFF' and header[8:] == b'WAVE', 'Unsupported WAV container')
        fmt = None
        size = path.stat().st_size
        while stream.tell() + 8 <= size:
            tag, length = struct.unpack('<4sI', stream.read(8))
            start = stream.tell()
            require(start + length <= size, 'Truncated WAV chunk')
            if tag == b'fmt ':
                require(length >= 16, 'Invalid WAV format chunk')
                fmt = struct.unpack('<HHIIHH', stream.read(16))
            stream.seek(start + length + (length & 1))
        require(fmt is not None, 'Missing WAV format')
    code, channels, rate, _, align, bits = fmt
    require((code == 1 and bits in (16, 24)) or (code == 3 and bits == 32), 'Unsupported native sample encoding')
    require(channels in (1, 2) and 8000 <= rate <= 384000 and align == channels * bits // 8, 'Invalid sample clock')
    info = sf.info(str(path))
    require(info.frames > 0 and info.channels == channels and info.samplerate == rate, 'Invalid WAV metadata')
    peak=0.0
    with sf.SoundFile(str(path)) as stream:
        for block in stream.blocks(blocksize=65536,dtype='float64',always_2d=True):
            require(np.isfinite(block).all(),'Nonfinite sample PCM')
            peak=max(peak,float(np.max(np.abs(block))))
    require(peak>0,'Silent sample')
    return {'frames': info.frames, 'rate': rate, 'channels': channels}


## @brief Handle sample hash.
# @param prov Prov.
# @param row Row.
# @return Result of sample hash.
def sample_hash(prov, row):
    matches = []
    for s in prov['samples']:
        name = s.get('sample_relative_path', s.get('relative_path'))
        if name is not None:
            match = name.replace('\\', '/') == row['wav']
        else:
            match = s.get('midi') == row['root_midi']
        if match:
            matches.append(s.get('bank_wav_sha256', s.get('sha256')))
    require(bool(matches) and len(set(matches)) == 1 and matches[0], 'Missing or ambiguous sample fingerprint: ' + row['wav'])
    return matches[0]


## @brief Inspect view.
# @param root Project or workspace root directory.
# @param view View.
# @param cache Cache.
# @return Mapping containing the computed records.
def inspect_view(root, view, cache):
    zones = relative(root, view['zones'])
    provenance = relative(root, view['provenance'])
    prov = read_json(provenance)
    zhash, phash = sha(zones), sha(provenance)
    require(zhash == prov['zones_sha256'], 'Zone fingerprint mismatch')
    require(zhash == view.get('zones_sha256', zhash) and phash == view.get('provenance_sha256', phash), 'Registry fingerprint mismatch')
    require(prov['instrument_id'] == view.get('instrument_id', prov['instrument_id']) and prov['preset_id'] == view.get('preset_id', prov['preset_id']), 'Bank identity mismatch')
    with zones.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        require(reader.fieldnames == FIELDS, 'Invalid zone manifest header')
        rows = list(reader)
    require(bool(rows), 'Empty zone manifest')
    notes = {}
    assets = {}
    for row in rows:
        require(set(row) == set(FIELDS) and all(v is not None for v in row.values()), 'Invalid zone row')
        row['wav'] = row['wav'].replace('\\', '/')
        for k in ('min_midi','max_midi','root_midi','release_ms','loop_start','loop_end'):
            row[k] = -1 if row[k] == '-' else int(row[k])
        lo, hi, pitch = (row[k] for k in ('min_midi','max_midi','root_midi'))
        require(0 <= lo <= hi <= 127 and 0 <= pitch <= 127 and 1 <= row['release_ms'] <= 30000, 'Invalid zone range or release')
        sample = relative(zones.parent, row['wav'])
        if sample not in cache:
            cache[sample] = dict(wav_info(sample), sha256=sha(sample))
        asset = cache[sample]
        require(asset['sha256'] == sample_hash(prov, row), 'Sample fingerprint mismatch: ' + str(sample))
        a,b = row['loop_start'], row['loop_end']
        require((a < 0 and b < 0) or (0 <= a < b-1 and b <= asset['frames']), 'Invalid loop points')
        assets[str(sample)] = asset['sha256']
        for midi in range(lo, hi+1):
            require(midi not in notes, 'Overlapping zone ranges')
            notes[midi] = dict(row, **asset)
    return dict(id=view['id'], zones=str(zones), provenance=str(provenance), zones_sha256=zhash,
                provenance_sha256=phash, instrument_id=prov['instrument_id'], preset_id=prov['preset_id'],
                pitches=sorted(notes), notes=notes, assets=assets, historical_audio_hash_comparison=prov.get('historical_audio_hash_comparison'), source_sfz_sha256=prov.get('source_sfz_sha256'), mapping_policy=prov.get('mapping_policy'), max_sample_shift_semitones=prov.get('max_sample_shift_semitones'))


## @brief Map target MIDI notes to the nearest recorded key within the configured limit.
# @param pitches Pitches.
# @param limit Maximum permitted value or count.
# @return Result of handpan pitch map.
def handpan_pitch_map(pitches, limit):
    """Map target MIDI notes to the nearest recorded key within the configured limit."""
    require(type(limit) is int and 0 <= limit <= 12, 'Invalid handpan sample shift limit')
    require(bool(pitches), 'Empty handpan pitch coverage')
    mapping = {}
    for midi in range(128):
        source = min(pitches, key=lambda p: (abs(p-midi), p))
        if abs(source-midi) <= limit:
            mapping[midi] = source
    return mapping


## @brief Inspect registry.
# @param root Project or workspace root directory.
# @param config Configuration for the operation.
# @return Result of inspect registry.
def inspect_registry(root=ROOT, config=CONFIG):
    root = Path(root).resolve()
    cache = {}
    results = []
    for entry in load_registry(config):
        result = dict(entry, status='ready', errors=[], inspected_views=[], polyphonic=entry['dispatch']!='ddsp')
        if entry['dispatch'] == 'ddsp':
            result.update(status='separate_backend', errors=['Strict pitch and duration compatibility not established'])
        else:
            for view in entry['views']:
                try:
                    observed = inspect_view(root, view, cache)
                    if 'source_candidates' in entry:
                        require(observed['source_sfz_sha256'] in {c['sha256'] for c in entry['source_candidates']}, 'Fixed bank SFZ fingerprint mismatch')
                        require(observed['mapping_policy'] == entry['mapping_policy'] and observed['max_sample_shift_semitones'] == entry['max_sample_shift'], 'Fixed bank mapping policy mismatch')
                    result['inspected_views'].append(observed)
                except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
                    result['errors'].append(view['id'] + ': ' + str(exc))
            if result['errors']:
                result['status'] = 'blocked'
            else:
                result['supported_midi'] = sorted(set.intersection(*(set(v['pitches']) for v in result['inspected_views'])))
                if 'declared_midi' in entry and result['supported_midi'] != entry['declared_midi']:
                    result.update(status='blocked', errors=['Pitch coverage differs from packaged registry'])
                if not result['supported_midi']:
                    result.update(status='blocked', errors=['No common pitch coverage'])
                if entry['dispatch']=='handpan' and result['status']=='ready':
                    result['recorded_midi'] = result['supported_midi']
                    try:
                        result['pitch_map'] = handpan_pitch_map(result['recorded_midi'], entry.get('max_sample_shift',0))
                        result['supported_midi'] = sorted(result['pitch_map'])
                    except ValueError as exc:
                        result.update(status='blocked',errors=[str(exc)])
        results.append(result)
    return results


## @brief Handle peak polyphony.
# @param events Note event sequence.
# @return Result of peak polyphony.
def peak_polyphony(events):
    points = [(e[k], delta) for e in events for k,delta in (('start_sample',1),('end_sample',-1))]
    n = peak = 0
    for _, delta in sorted(points):
        n += delta
        peak = max(peak,n)
    return peak


## @brief Return per-event view weights without changing the performance clock.
# @param entry Entry.
# @param events Note event sequence.
# @param root Project or workspace root directory.
# @param steelpan_proxy Steelpan proxy.
# @return Mapping containing the computed records.
def routing(entry, events, root, steelpan_proxy=False):
    """Return per-event view weights without changing the performance clock."""
    from workflow_functions import component
    dispatch = entry['dispatch']
    if dispatch == 'single':
        return {e['id']: [(entry['views'][0]['id'],1.0)] for e in events}
    if dispatch == 'mallet':
        bank = component('mallet_bank', root)
        proxy = component('mallet_replacement', root).midi_velocity
        program = entry['program']
        return {e['id']: [(program+'_'+k,w) for k,w in bank.crossfade(program,proxy(e['target_rms_dbfs'])).items()] for e in events}
    source = relative(root, entry['source_root'])
    if dispatch == 'handpan':
        bank = component('handpan_bank', root)
        lock,_ = bank.lockfile()
        _,groups,_ = bank.parse_sfz(source,source/lock['source_sfz'])
        selected = bank.choose_events([dict(e,midi=entry['pitch_map'][e['midi']]) for e in events],groups,entry['seed'])
        return {e['id']: [('slot_%02d'%e['slot'],1.0)] for e in selected}
    if dispatch == 'steelpan':
        bank = component('steelpan_bank', root)
        if not steelpan_proxy and any('velocity' not in e for e in events):
            raise ValueError('Steelpan requires event velocities or explicit --steelpan-rms-proxy')
        proxy = component('mallet_replacement', root).midi_velocity
        _,groups,_ = bank.parse_sfz(source)
        selected = bank.choose([dict(e,velocity=e.get('velocity',proxy(e['target_rms_dbfs']))) for e in events],groups,entry['seed'])
        return {e['id']: [(e['native_view'],1.0)] for e in selected}
    raise ValueError('Unsupported dispatch')


## @brief Handle default piano release ms.
# @return Result of default piano release ms.
def default_piano_release_ms():
    value = read_json(Path(__file__).parent / "instrument_replacement/decay_policy.json")["profiles"]["piano"]["default_release_ms"]
    require(type(value) is int and value in (90, 250, 500), "Invalid default piano release")
    return value


## @brief Handle screen.
# @param entry Entry.
# @param performance Performance contract or performance data.
# @param root Project or workspace root directory.
# @param include_optional Include optional.
# @param steelpan_proxy Steelpan proxy.
# @param piano_natural Piano natural.
# @param piano_release_ms Piano release ms (milliseconds).
# @return Result of screen.
def screen(entry, performance, root=ROOT, *, include_optional=False, steelpan_proxy=False, piano_natural=False, piano_release_ms=None):
    result = {'id':entry['id'],'name':entry['name'],'status':'blocked','reasons':list(entry['errors']), 'passes':[], 'warnings':[], 'family':entry['family']}
    if entry['status'] != 'ready':
        return result
    if (entry.get('opt_in') or any(v.get('historical_audio_hash_comparison') == 'not_performed' for v in entry['inspected_views'])) and not include_optional:
        result.update(status='opt_in_required',reasons=['Optional or provisionally qualified bank'])
        return result
    events = performance['events']; rate = performance['clock']['sample_rate']
    views = {v['id']:v for v in entry['inspected_views']}
    missing = sorted({e['midi'] for e in events} - set(entry['supported_midi']))
    if missing:
        result['reasons'].append('Unsupported MIDI pitches: '+str(missing)); return result
    try:
        assignments = routing(entry,events,root,steelpan_proxy)
        family = entry.get('decay_family',entry['family'])
        require(piano_release_ms is None or (type(piano_release_ms) is int and piano_release_ms in (90,250,500)), 'Unsupported piano release')
        require(not (piano_natural and piano_release_ms is not None), 'Natural piano and explicit damper release are mutually exclusive')
        policies = {key: tail_policy(Path(v['zones']),family,'natural_decay' if family=='piano' and piano_natural else 'auto',None) for key,v in views.items()}
        effective_release = (piano_release_ms if piano_release_ms is not None else default_piano_release_ms()) if family == "piano" and not piano_natural else None
        passes = {}; timeline = performance['clock']['source_frames']; shifts=[]
        for event in events:
            for view_id,weight in assignments[event['id']]:
                v = views[view_id]
                source_key = entry['pitch_map'][event['midi']] if entry['dispatch']=='handpan' else event['midi']
                z = v['notes'][source_key]
                mode,minimum = policies[view_id]
                delta = event['midi']-z['root_midi']; shifts.append(abs(delta))
                if 'max_sample_shift' in entry and abs(delta)>entry['max_sample_shift']:
                    raise ValueError('Sample pitch shift exceeds bank policy')
                step = 2**(delta/12)*z['rate']/rate
                available = math.ceil(z['frames']/step)
                length = event['end_sample']-event['start_sample']
                if z['loop_start']<0 and available<length:
                    raise ValueError('Sample exhausts before note-off: '+event['id']+' MIDI '+str(event['midi']))
                if mode=='natural_decay': timeline=max(timeline,event['start_sample']+available)
                if mode in ('damper_proxy','minimum_ring'):
                    release = effective_release if mode=='damper_proxy' and effective_release is not None else z['release_ms']
                    desired = max(length, math.floor(rate*minimum/1000+.5)) + math.floor(rate*release/1000+.5)
                    timeline=max(timeline,event['start_sample']+min(available,desired))
                gain = event['target_rms_dbfs']+20*math.log10(weight)
                if entry['dispatch']=='mallet' and not -72<=gain<=-10:
                    raise ValueError('Layer target outside approved RMS bounds: '+event['id'])
                row = dict(event,target_rms_dbfs=gain)
                p = passes.setdefault(view_id,dict(view=view_id,zones=v['zones'],provenance=v['provenance'],zones_sha256=v['zones_sha256'],provenance_sha256=v['provenance_sha256'],asset_sha256=v['assets'],instrument_id=v['instrument_id'],preset_id=v['preset_id'],tail_mode=mode,minimum_ms=minimum,events=[]))
                p['events'].append(row)
                if family=='piano' and piano_release_ms is not None:
                    require(mode=='damper_proxy','Explicit piano release requires damper mode')
                if mode=='damper_proxy' and effective_release is not None:
                    p['release_override_ms']=effective_release
                if entry['dispatch']=='handpan':
                    p.setdefault('sample_keys',{})[event['midi']] = source_key
        require(timeline*8 < 2**32-40, 'Generated timeline exceeds RIFF WAV limit')
        result.update(status='compatible',reasons=[],passes=list(passes.values()),required_render_frames=timeline,max_sample_shift_semitones=max(shifts),historical_mix_gain_db=entry.get('historical_mix_gain_db'),gain_policy='source_guided; +24 dB final correction guard; historical fixed mix gain is reference metadata, not an additional gain')
        if entry['dispatch']=='handpan':
            result['sample_pitch_mapping'] = [dict(event_id=e['id'],midi=e['midi'],recorded_midi=entry['pitch_map'][e['midi']],shift_semitones=e['midi']-entry['pitch_map'][e['midi']]) for e in events]
            if any(x['shift_semitones'] for x in result['sample_pitch_mapping']):
                result['warnings'].append('Pitch-extended handpan: shifted sample playback; acoustic qualification pending')
        if timeline>performance['clock']['source_frames']:
            result['warnings'].append('Extend generated render clock for natural decay; preserve original event positions')
        if entry['dispatch']=='steelpan' and steelpan_proxy:
            result['warnings'].append('Explicit RMS-to-velocity proxy; not measured MIDI velocity or historical steelpan fixture velocity')
    except (OSError,ValueError,KeyError,RuntimeError,TypeError,IndexError) as exc:
        result['reasons'].append(str(exc))
    return result


## @brief Handle compatibility.
# @param performance_path Path to the performance contract.
# @param root Project or workspace root directory.
# @param config Configuration for the operation.
# @param options Options.
# @return Mapping containing the computed records.
def compatibility(performance_path, root=ROOT, config=CONFIG, **options):
    performance_path=Path(performance_path)
    performance=validate(read_json(performance_path))
    require(performance['clock']['sample_rate']==44100 and performance['events'], 'Expected a nonempty 44.1 kHz performance')
    require(all(e['end_sample']<=performance['clock']['source_frames'] for e in performance['events']), 'Event extends beyond original source clock')
    results=[screen(e,performance,root,**options) for e in inspect_registry(root,config)]
    return dict(schema='music.instrument-compatibility/1',performance_sha256=sha(performance_path),registry_sha256=sha(Path(config)),event_count=len(performance['events']),peak_polyphony=peak_polyphony(performance['events']),midi_pitches=sorted({e['midi'] for e in performance['events']}),instruments=results)


## @brief Handle inventory.
# @param root Project or workspace root directory.
# @param config Configuration for the operation.
# @return Mapping containing the computed records.
def inventory(root=ROOT, config=CONFIG):
    results=inspect_registry(root,config)
    for e in results:
        for view in e['inspected_views']:
            view.pop('notes');view.pop('assets')
    return dict(schema='music.instrument-inventory/1',registry_sha256=sha(Path(config)),instruments=results)


## @brief Stage a fixed native map from a pinned SFZ without modifying source assets.
# @param instrument_id Instrument id.
# @param root Project or workspace root directory.
# @param config Configuration for the operation.
# @param source Source input.
# @return Mapping containing the computed records.
def stage_fixed_bank(instrument_id, *, root=ROOT, config=CONFIG, source=None):
    """Stage a fixed native map from a pinned SFZ without modifying source assets."""
    import shutil
    import tempfile
    from workflow_functions import component
    root=Path(root).resolve()
    entry=next((x for x in load_registry(config) if x['id']==instrument_id),None)
    require(entry is not None and 'source_candidates' in entry, 'Instrument has no fixed SFZ staging policy')
    matching=[]
    for candidate in entry['source_candidates']:
        p=relative(root,candidate['path'])
        if source is not None and p!=Path(source).resolve(): continue
        if p.is_file() and sha(p)==candidate['sha256']: matching.append(p)
    require(len(matching)==1, 'Expected exactly one pinned SFZ; supply --source if multiple editions are installed')
    sfz=matching[0]
    helper=component('native_instruments',root)
    regions=helper.parse_regions(sfz,root)
    maximum=entry['max_sample_shift']; policy=entry['mapping_policy']
    if policy in ('marimba','vibraphone'):
        mapping=helper.create_map(regions,policy,maximum)
    else:
        mapping={}
        for pitch in range(128):
            eligible=[r for r in regions if r['lo']<=pitch<=r['hi'] and abs(r['root']-pitch)<=maximum]
            if eligible:
                mapping[pitch]=min(eligible,key=lambda r:(abs((r['lovel']+r['hivel'])/2-63.5),abs(r['root']-pitch),r['id']))
    require(bool(mapping),'No eligible sample mapping')
    destination=relative(root,entry['views'][0]['zones']).parent
    require(not destination.exists(),'Bank destination already exists; refuse to overwrite')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.bank-',dir=str(destination.parent)) as tmp:
        stage=Path(tmp)/'bank'; stage.mkdir(); (stage/'samples').mkdir()
        source_assets={r['sample_rel']:sha(r['sample']) for r in regions}; assets={}; rows=[]
        for pitch,region in sorted(mapping.items()):
            src=region['sample']; fingerprint=source_assets[region['sample_rel']]
            require(sha(src)==fingerprint,'Source sample changed during staging')
            name='samples/'+fingerprint[:16]+'_'+src.name
            dest=stage/name
            if name not in assets:
                shutil.copyfile(src,dest); require(sha(dest)==fingerprint,'Staged sample changed'); wav_info(dest)
                assets[name]={'sample_relative_path':name,'bank_wav_sha256':fingerprint,'source_relative_path':region['sample_rel']}
            rows.append([pitch,pitch,region['root'],name,600,'-','-'])
        zones=stage/'zones.tsv'
        with zones.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream,delimiter='\t',lineterminator='\n'); writer.writerow(FIELDS);writer.writerows(rows)
        ids={'marimba_t2':'vcsl_marimba_mid_v1','marimba_t3':'vcsl_marimba_mid_t3_v1','vibraphone_fixed':'vcsl_vibraphone_hard_v2_v1','pipe_organ_quiet_pedal':'vcsl_pipe_organ_quiet_pedal_fixed_v1'}
        prov=dict(schema='music.sample-bank/1',instrument_id=ids.get(instrument_id,instrument_id),preset_id='fixed-'+instrument_id,zones_sha256=sha(zones),samples=list(assets.values()),source_sfz_sha256=sha(sfz),source_sfz=str(sfz.relative_to(root)),source_sample_sha256=source_assets,max_sample_shift_semitones=maximum,mapping_policy=policy,release_ms=600,source_declared_license=entry['license'],historical_audio_hash_comparison='not_performed',sfz_envelope_equivalent=False)
        (stage/'ASSET_PROVENANCE.json').write_text(json.dumps(prov,indent=2)+'\n',encoding='utf-8')
        inspect_view(stage,{'id':'default','zones':'zones.tsv','provenance':'ASSET_PROVENANCE.json'}, {})
        require(all(sha(root/k)==v for k,v in source_assets.items()),'Source sample changed during staging')
        stage.rename(destination)
    return {'status':'staged_needs_local_qualification','instrument':instrument_id,'bank':str(destination),'pitches':sorted(mapping),'source_sfz_sha256':prov['source_sfz_sha256'],'historical_audio_hash_comparison':'not_performed'}


## @brief Handle recognize selection.
# @param selection_path Path to the source selection record.
# @param output Output destination or result container.
# @param backend Backend.
# @param bp_exe Bp exe.
# @param bp_model Bp model.
# @return Mapping containing the computed records.
def recognize_selection(selection_path, output, *, backend='muscriptor', bp_exe=None, bp_model=None):
    from music_functions import recognize_stem, performance_from_recognition
    from stem_workflow import load_route, checked, outside
    selection_path=Path(selection_path).resolve(strict=True)
    selection=read_json(selection_path)
    require(selection['schema']=='music.stem-selection/1' and selection['confirmed_isolated'] is True,'Unconfirmed selection')
    route_path=Path(selection['route_manifest'])
    require(sha(route_path)==selection['route_sha256'],'Route manifest changed')
    route=load_route(route_path)
    require(route['route']!='author_stems' or selection['confirmed_stem_set'] is True,'Unconfirmed stem set')
    selected=[s for s in route['sources'] if s['id']==selection['selected_id']]
    require(len(selected)==1,'Invalid selected source'); checked(route['original'])
    for item in route['sources']: checked(item)
    source=Path(selection['recognition_audio']).resolve(strict=True)
    require(sha(source)==selection['audio']['prepared_sha256'],'Recognition source changed')
    output=Path(output).resolve();outside(output,Path(route['input_root']));output.mkdir(parents=True,exist_ok=False)
    report=recognize_stem(source,output/'recognition',backend=backend,bp_exe=bp_exe,bp_model=bp_model)
    require(report['backend']==backend,'Recognition backend mismatch')
    require(not report.get('stream_degraded') and not report.get('token_limit_warnings'),'Degraded recognition; inspect recognition/report.json')
    performance_from_recognition(source,output/'recognition',output/'performance.json')
    require(sha(source)==selection['audio']['prepared_sha256'],'Recognition source changed during inference');checked(route['original'])
    for item in route['sources']: checked(item)
    return {'status':'recognized','performance':str(output/'performance.json'),'performance_sha256':sha(output/'performance.json'),'selection_sha256':sha(selection_path),'backend':backend,'event_count':report['events']}



## @brief Create a verified render-local map without changing the original bank.
# @param view View.
# @param folder Folder.
# @return Tuple containing the resulting values.
def materialize_handpan_view(view, folder):
    """Create a verified render-local map without changing the original bank."""
    zones, provenance = Path(view['zones']), Path(view['provenance'])
    mapping = view.get('sample_keys', {e['midi']:e['midi'] for e in view['events']})
    release_override = view.get('release_override_ms')
    if release_override is None and not any(midi != source for midi,source in mapping.items()):
        return zones, provenance
    original = inspect_view(zones.parent, dict(id=view['view'],zones=zones.name,provenance=provenance.name), {})
    require(original['zones_sha256']==view['zones_sha256'] and original['provenance_sha256']==view['provenance_sha256'], 'Handpan bank changed')
    require(original['assets']==view['asset_sha256'], 'Handpan sample assets changed')
    bank = folder/'pitch_map'; bank.mkdir(); (bank/'samples').mkdir()
    rows=[]; assets={}
    for midi, source in sorted(mapping.items()):
        z=original['notes'][source]
        src=relative(zones.parent,z['wav']); fingerprint=original['assets'][str(src)]
        name='samples/'+fingerprint+'.wav'
        if name not in assets:
            shutil.copyfile(src,bank/name)
            require(sha(bank/name)==fingerprint and sha(src)==fingerprint,'Handpan sample changed during staging')
            assets[name]=dict(sample_relative_path=name,bank_wav_sha256=fingerprint)
        rows.append([midi,midi,z['root_midi'],name,release_override if release_override is not None else z['release_ms'],z['loop_start'],z['loop_end']])
    out=bank/'zones.tsv'
    with out.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n');writer.writerow(FIELDS);writer.writerows(rows)
    prov=bank/'ASSET_PROVENANCE.json'
    prov.write_text(json.dumps(dict(instrument_id=view['instrument_id'],preset_id=view['preset_id'],zones_sha256=sha(out),samples=list(assets.values()),parent_zones_sha256=view['zones_sha256'],parent_provenance_sha256=view['provenance_sha256'],sample_keys=mapping,release_override_ms=release_override),indent=2)+'\n',encoding='utf-8')
    inspect_view(bank,dict(id=view['view'],zones=out.name,provenance=prov.name),{})
    return out,prov


## @brief Execute verified native passes and recover their headroom before summing.
# @param performance_path Path to the performance contract.
# @param instrument Instrument identifier or description.
# @param renderer Native renderer executable or renderer interface.
# @param output Output destination or result container.
# @param root Project or workspace root directory.
# @param config Configuration for the operation.
# @param include_optional Include optional.
# @param steelpan_proxy Steelpan proxy.
# @param piano_natural Piano natural.
# @param piano_release_ms Piano release ms (milliseconds).
# @return Result of render candidate.
def render_candidate(performance_path, instrument, renderer, output, *, root=ROOT, config=CONFIG,
                     include_optional=False, steelpan_proxy=False, piano_natural=False, piano_release_ms=None):
    """Execute verified native passes and recover their headroom before summing."""
    from instrument_replacement.native_helpers import write
    performance_path=Path(performance_path).resolve(strict=True)
    renderer=Path(renderer).resolve(strict=True)
    output=Path(output).resolve()
    performance=validate(read_json(performance_path))
    require(performance['clock']['sample_rate']==44100 and performance['events'], 'Expected a nonempty 44.1 kHz performance')
    require(all(e['end_sample']<=performance['clock']['source_frames'] for e in performance['events']), 'Event extends beyond source clock')
    fingerprint=sha(performance_path)
    registry_fingerprint=sha(Path(config))
    entry=next((e for e in inspect_registry(root,config) if e['id']==instrument),None)
    require(entry is not None,'Unknown instrument: '+instrument)
    plan=screen(entry,performance,root,include_optional=include_optional,steelpan_proxy=steelpan_proxy,piano_natural=piano_natural,piano_release_ms=piano_release_ms)
    require(plan['status']=='compatible','Instrument not compatible: '+'; '.join(plan['reasons']))
    version=subprocess.check_output([str(renderer),'--renderer-version'],text=True).strip()
    require(version=='i332b2b-headroom-progress-v1','Rebuild the integrated native renderer')
    output.mkdir(parents=True,exist_ok=False)
    frames=plan['required_render_frames']; rate=performance['clock']['sample_rate']
    total=np.zeros((frames,2),dtype=np.float64)
    evidence=[]
    for index,view in enumerate(plan['passes']):
        folder=output/('pass_%02d'%index);folder.mkdir()
        derived=dict(performance,performance_id=performance['performance_id']+'-pass-%02d'%index,
                     clock=dict(performance['clock'],source_frames=frames),
                     provenance=dict(performance['provenance'],parent_performance_sha256=fingerprint),
                     events=[{k:v for k,v in e.items() if k!='legacy'} for e in view['events']])
        path=folder/'performance.json';write(path,derived)
        zones=Path(view['zones']);prov=Path(view['provenance'])
        require(sha(zones)==view['zones_sha256'] and sha(prov)==view['provenance_sha256'],'Mapping changed before rendering')
        require(all(sha(Path(p))==h for p,h in view['asset_sha256'].items()),'Sample changed before rendering')
        native=folder/'native.wav'
        render_zones,render_prov=materialize_handpan_view(view,folder)
        render_hashes=(sha(render_zones),sha(render_prov))
        report=render_performance(path,render_zones,renderer,native,view['instrument_id'],view['preset_id'],render_prov,
                                  tail_mode=view['tail_mode'],minimum_ms=view['minimum_ms'],require_headroom=True,native_log=folder/'native.log')
        samples,sr=sf.read(native,dtype='float64',always_2d=True)
        require(sr==rate and samples.shape==total.shape and np.isfinite(samples).all(),'Native pass clock or PCM mismatch')
        require(math.isclose(float(np.max(np.abs(samples))),report['native_peak_before_headroom']*report['output_gain'],rel_tol=1e-6,abs_tol=1e-8),'Native headroom mismatch')
        total+=samples/report['output_gain'];del samples
        require(sha(zones)==view['zones_sha256'] and sha(prov)==view['provenance_sha256'] and all(sha(Path(p))==h for p,h in view['asset_sha256'].items()),'Bank changed during rendering')
        require((sha(render_zones),sha(render_prov))==render_hashes,'Render-local mapping changed during rendering')
        if render_zones!=zones:
            inspect_view(render_zones.parent,dict(id=view['view'],zones=render_zones.name,provenance=render_prov.name),{})
        evidence.append(report)
    require(sha(performance_path)==fingerprint and sha(Path(config))==registry_fingerprint,'Performance or registry changed during rendering')
    peak=float(np.max(np.abs(total)))
    require(math.isfinite(peak) and peak>0,'Invalid generated signal')
    headroom=.966/peak if peak>1 else 1.
    native=output/'native.wav';sf.write(native,total*headroom,rate,subtype='FLOAT')
    (output/'native.log').write_text('HEADROOM\t{:.17g}\t{:.17g}\n'.format(peak,headroom),encoding='utf-8')
    report=dict(schema='music.instrument-native-render/1',status='rendered_native_only',instrument=instrument,
                performance_sha256=fingerprint,registry_sha256=registry_fingerprint,renderer_sha256=sha(renderer),
                native_sha256=sha(native),frames=frames,sample_rate=rate,peak_before_headroom=peak,headroom_gain=headroom,
                passes=evidence,plan=plan)
    write(output/'native_report.json',report)
    return report

## @brief Execute the command-line entry point.
# @param argv Command-line arguments.
# @return Process exit status.
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('inventory');p.add_argument('output',type=Path)
    p=sub.add_parser('screen');p.add_argument('performance',type=Path);p.add_argument('output',type=Path);p.add_argument('--include-optional',action='store_true');p.add_argument('--steelpan-rms-proxy',action='store_true')
    p=sub.add_parser('stage');p.add_argument('instrument');p.add_argument('--source',type=Path)
    p=sub.add_parser('render');p.add_argument('performance',type=Path);p.add_argument('instrument');p.add_argument('renderer',type=Path);p.add_argument('output',type=Path);p.add_argument('--include-optional',action='store_true');p.add_argument('--steelpan-rms-proxy',action='store_true')
    p=sub.add_parser('recognize');p.add_argument('selection',type=Path);p.add_argument('output',type=Path);p.add_argument('--backend',choices=('muscriptor','basicpitch-cfp'),default='muscriptor');p.add_argument('--bp-exe',type=Path);p.add_argument('--bp-model',type=Path)
    for name in ('screen','render'):
        group=sub.choices[name].add_mutually_exclusive_group()
        group.add_argument('--piano-natural',action='store_true')
        group.add_argument('--piano-release-ms',type=int,choices=(90,250,500))
    for p in sub.choices.values():
        p.add_argument('--registry',type=Path,default=CONFIG)
    a=parser.parse_args(argv)
    try:
        if a.command=='render':
            report=render_candidate(a.performance,a.instrument,a.renderer,a.output,config=a.registry,include_optional=a.include_optional,steelpan_proxy=a.steelpan_rms_proxy,piano_natural=a.piano_natural,piano_release_ms=a.piano_release_ms)
            print(json.dumps({k:report[k] for k in ('status','instrument','frames','native_sha256')},indent=2));return 0
        if a.command=='recognize':
            print(json.dumps(recognize_selection(a.selection,a.output,backend=a.backend,bp_exe=a.bp_exe,bp_model=a.bp_model),indent=2));return 0
        if a.command=='stage':
            print(json.dumps(stage_fixed_bank(a.instrument,config=a.registry,source=a.source),indent=2));return 0
        result=inventory(config=a.registry) if a.command=='inventory' else compatibility(a.performance,config=a.registry,include_optional=a.include_optional,steelpan_proxy=a.steelpan_rms_proxy,piano_natural=a.piano_natural,piano_release_ms=a.piano_release_ms)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'output':str(a.output),'instruments':[{k:e[k] for k in ('id','status')} for e in result['instruments']]},indent=2))
        return 0
    except (OSError,ValueError,KeyError,RuntimeError,TypeError,subprocess.SubprocessError) as exc:
        print('ERROR: '+str(exc),file=sys.stderr);return 2


if __name__=='__main__':
    raise SystemExit(main())
