#!/usr/bin/env python3
"""Batch standalone instrument replacements. Python 3.9+, WSL, numpy/scipy/soundfile/ffmpeg.
Install in PROJECT/scripts/standalone_swap.py. Run from any directory.
Never changes application configuration or research inputs/outputs.
Final MP3s are grouped by input song; reusable work and per-invocation CSV logs live under _runs.
Revision 5: select stems by track name, independent of path and audio extension.
Includes Revision 4 Demucs stem recovery without moving inputs.
"""
import argparse, csv, hashlib, json, math, os, re, shutil, subprocess, sys
from collections import Counter
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

AUDIO={'.wav','.flac','.mp3','.aiff','.aif','.ogg','.m4a','.aac','.opus','.wma'}
SUSTAIN={'kazoo','hurdy_gurdy','vibes_bowed','tenor_sax_nonvibrato','bass_recorder_sustain','pipe_organ_quiet_pedal','pipe_organ_quiet','lately_bass','synth_bass_lead'}
VIABILITY_FIELDS='stem_viability viability_reason volume_check note_density_check mix_rms_dbfs stem_rms_dbfs stem_relative_rms_db min_relative_rms_db song_duration_seconds note_coverage_seconds note_density_pct min_note_density_pct'.split()
FIELDS='input source route instrument instrument_name research_status research_reasons research_warnings compatibility render_status backend output event_count rendered_events max_shift_semitones outside_zone_notes outside_supported_notes over_declared_shift_notes short_sample_notes loop_extended_notes gain_over_24db_notes gain_capped_notes final_stem_gain_db final_mix_gain_db kazoo_players adaptations error native_log'.split()+VIABILITY_FIELDS+'checkpoint_dir reused_steps resume_note stem_origin demucs_cache_dir'.split()

## @brief Load.
# @param p Path or input value.
# @return Result of load.
def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
## @brief Handle safely.
# @param s S.
# @return Result of safe.
def safe(s):
    s=str(s); return (re.sub(r'[^a-zA-Z0-9._-]+','_',s).strip('._')[:70] or 'item')+'_'+hashlib.sha256(s.encode()).hexdigest()[:8]
## @brief Resolve.
# @param p Path or input value.
# @param root Project or workspace root directory.
# @return Result of resolve.
def resolve(p,root):
    p=Path(p)
    if not p.is_absolute(): p=root/p
    return p.resolve()
## @brief Convert an amplitude or ratio to decibels.
# @param v V.
# @return Result of db.
def db(v): return 20*math.log10(max(float(v),1e-30))
## @brief Compute root-mean-square amplitude.
# @param x Input value or array.
# @return Result of rms.
def rms(x): return math.sqrt(float(np.einsum('ij,ij->',x,x,dtype=np.float64))/max(1,x.size))
## @brief Decode.
# @param p Path or input value.
# @param sr Sample rate in Hz.
# @return Result of decode.
def decode(p,sr):
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(p),'-map','0:a:0','-ar',str(sr),'-ac','2','-f','f32le','-acodec','pcm_f32le','-'])
    a=np.frombuffer(raw,dtype='<f4').reshape(-1,2).copy()
    if not len(a) or not np.isfinite(a).all(): raise ValueError('Invalid audio: '+str(p))
    return a

## @brief Fit.
# @param a First input.
# @param n Count or length.
# @param sr Sample rate in Hz.
# @param label Display label.
# @return Result of fit.
def fit(a,n,sr,label):
    if abs(len(a)-n)>round(.075*sr): raise ValueError('Duration differs by >75 ms: '+str(label))
    if len(a)>=n: return a[:n]
    return np.pad(a,((0,n-len(a)),(0,0)))

## @brief Run.
# @param cmd Cmd.
# @param log Log destination.
# @param root Project or workspace root directory.
def run(cmd,log,root):
    cmd=list(map(str,cmd)); log.parent.mkdir(parents=True,exist_ok=True)
    print('+', ' '.join(cmd),flush=True)
    with log.open('w',encoding='utf-8') as f:
        f.write(repr(cmd)+'\n'); f.flush()
        proc=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
        for line in proc.stdout:
            f.write(line); f.flush(); print(line,end='',flush=True)
        code=proc.wait()
    if code: raise RuntimeError('Exit {}. See {}'.format(code,log))

## @brief Handle helptext.
# @param app App.
# @param command Subprocess command and arguments.
# @param root Project or workspace root directory.
# @return Result of helptext.
def helptext(app,command,root):
    p=subprocess.run([sys.executable,str(app),command,'--help'],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if p.returncode: raise RuntimeError('Cannot inspect '+command+': '+p.stdout)
    return p.stdout

## @brief Handle primaries.
# @param root Project or workspace root directory.
# @return Result of primaries.
def primaries(root):

    files=[p for p in root.iterdir() if p.is_file() and p.suffix.lower() in AUDIO]
    solo=root/'single_instrument_song'
    if solo.is_dir(): files.extend(p for p in solo.iterdir() if p.is_file() and p.suffix.lower() in AUDIO)
    return sorted(p.relative_to(root).as_posix() for p in files)

## @brief Normalize a source filename without treating arbitrary dots as audio extensions.
# @param value Value to process.
# @return Result of track basename.
def track_basename(value):
    """Normalize a source filename without treating arbitrary dots as audio extensions."""
    name=str(value).replace('\\','/').rsplit('/',1)[-1].strip()
    if Path(name).suffix.casefold() in AUDIO:
        name=Path(name).stem
    return name.casefold()


## @brief Names for a resolved route source, including a song-prefix-free track name.
# @param source Source input.
# @param primary Primary.
# @return Result of stem aliases.
def stem_aliases(source,primary):
    """Names for a resolved route source, including a song-prefix-free track name."""
    song=track_basename(primary)
    names=set()
    for value in (source.get('id'),source.get('path')):
        if not value: continue
        name=track_basename(value)
        if not name: continue
        names.add(name)

        if song and name.startswith(song):
            rest=name[len(song):]
            if rest and rest[0] in ' \t_-.:':
                label=rest.lstrip(' \t_-.:')
                if label: names.add(label)
    return names


## @brief Resolve user track names against the active route, not the filesystem.
# @param sources Sources.
# @param selectors Selectors.
# @param primary Primary.
# @return List of resulting items.
def select_stem_sources(sources,selectors,primary):
    """Resolve user track names against the active route, not the filesystem."""
    if not selectors: return list(sources)
    indexed=[(source,stem_aliases(source,primary)) for source in sources]
    available='; '.join('{} ({})'.format(s['id'], ', '.join(sorted(names))) for s,names in indexed)
    selected=set()
    for raw in selectors:
        selector=str(raw).strip().replace('\\','/')
        if not selector: raise ValueError('Empty --stem value')
        if '/' in selector:

            matches=[s for s,_ in indexed if selector.casefold() in
                     {str(s.get(k,'')).replace('\\','/').casefold() for k in ('id','path')}]
        else:
            name=track_basename(selector)
            matches=[s for s,names in indexed if name in names]
        if not matches:
            raise ValueError('No selectable source matches --stem {!r}; available: {}'.format(raw,available))
        if len(matches)>1:
            raise ValueError('Ambiguous --stem {!r}; matches: {}. Use a full filename or exact route source ID.'.format(raw,', '.join(str(s['id']) for s in matches)))
        selected.add(matches[0]['id'])
    return [s for s in sources if s['id'] in selected]


## @brief Choose renderer.
# @param root Project or workspace root directory.
# @param explicit Explicit.
# @return Result of choose renderer.
def choose_renderer(root,explicit):
    if explicit: return resolve(explicit,root)
    for name in ('cmake-build-release/m321a_render.exe','cmake-build-release/m321a_render','cmake-build-m321a/m321a_render.exe','cmake-build-m321a/m321a_render'):
        p=root/name
        if p.is_file(): return p
    return None

## @brief Never use a replacement stem in lieu of a full mix.
# @param folder Folder.
# @param reintegrate Reintegrate.
# @return Result of final audio.
def final_audio(folder,reintegrate):
    """Never use a replacement stem in lieu of a full mix."""
    files=[p for p in folder.rglob('*.wav') if p.is_file() and 'listening' not in p.name.lower()]
    for predicate in (lambda p:p.name.startswith('transformed_mix'),lambda p:p.name=='replacement_mix.wav' or p.name.startswith('replacement_mix__')):
        hit=[p for p in files if predicate(p)]
        if len(hit)==1: return hit[0]
        if len(hit)>1: raise ValueError('Ambiguous native mix outputs: '+str(hit))
    if not reintegrate:
        hit=[p for p in files if p.name=='replacement.wav']
        if len(hit)==1: return hit[0]
    raise ValueError('No unambiguous native final audio output found in '+str(folder))

## @brief Inspect zones.
# @param inst Inst.
# @param root Project or workspace root directory.
# @return List of resulting items.
def inspect_zones(inst,root):
    rows=[]
    for v in inst.get('inspected_views',[]):
        path=resolve(v['zones'],root)
        limit=v.get('max_sample_shift_semitones')
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader((l for l in f if l.strip() and not l.lstrip().startswith('#')),delimiter='\t')
            if not {'min_midi','max_midi','root_midi','wav'}.issubset(reader.fieldnames or []): raise ValueError('Invalid zone table: '+str(path))
            for r in reader:
                p=resolve(r['wav'].strip(),path.parent)
                if not p.is_file(): raise FileNotFoundError(p)
                lo,hi,note=[int(r[k]) for k in ('min_midi','max_midi','root_midi')]
                if not 0<=lo<=hi<=127 or not 0<=note<=127: raise ValueError('Invalid MIDI zone in '+str(path))
                rows.append((lo,hi,note,str(p),None if limit is None else float(limit),str(v.get('id',''))))
    if not rows: raise ValueError('No inspected sample zones')
    return list(dict.fromkeys(rows))

## @brief Handle sample.
# @param path Filesystem path.
# @param root_midi Root midi.
# @param pitch Pitch value or pitch index.
# @param sr Sample rate in Hz.
# @param cents Cents.
# @param cap Cap.
# @return Result of sample.
@lru_cache(maxsize=16)
def sample(path,root_midi,pitch,sr,cents,cap):
    ratio_pitch=2**(-(pitch-root_midi+cents/100)/12)
    with sf.SoundFile(path) as f:
        ratio=sr/f.samplerate*ratio_pitch

        count=min(len(f),max(2,math.ceil(cap/ratio)+64)); x=f.read(count,dtype='float32',always_2d=True)[:,:2]
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid sample: '+path)
    if abs(ratio-1)>1e-8:

        frac=Fraction(ratio).limit_denominator(1024)
        if frac.numerator==0: raise ValueError('Resample ratio below numerical limit')
        x=resample_poly(x,frac.numerator,frac.denominator,axis=0).astype(np.float32)
    return x[:cap]

## @brief Handle fade.
# @param x Input value or array.
# @param n Count or length.
# @param front Front.
def fade(x,n,front=False):
    n=min(len(x),max(0,int(n)))
    if n:
        ramp=np.linspace(0,1,n,dtype=np.float32)[:,None]
        if front: x[:n]*=ramp
        else: x[-n:]*=ramp[::-1]

## @brief Handle sustain.
# @param x Input value or array.
# @param n Count or length.
# @param sr Sample rate in Hz.
# @return Result of sustain.
def sustain(x,n,sr):
    if len(x)>=n: return x[:n].copy()
    if len(x)<32: return np.pad(x,((0,n-len(x)),(0,0)))
    size=max(8,min(len(x)//3,round(.35*sr)))
    starts=range(max(1,len(x)//8),len(x)-size+1,max(1,size//2))
    start=max(starts,key=lambda a:rms(x[a:a+size]))
    block=x[start:start+size]; cf=max(1,min(round(.025*sr),len(block)//4))
    y=np.zeros((n+len(block),x.shape[1]),np.float32); pos=min(start+len(block),n); y[:pos]=x[:pos]
    w=np.linspace(0,1,cf,dtype=np.float32)[:,None]
    while pos<n:
        a=pos-cf; y[a:pos]=y[a:pos]*(1-w)+block[:cf]*w; y[pos:a+len(block)]=block[cf:]; pos=a+len(block)
    return y[:n]

## @brief Validate performance.
# @param p Path or input value.
# @param allow_empty Allow empty.
# @return Tuple containing the resulting values.
def validate_performance(p,allow_empty=False):
    if p.get('schema')!='music.performance/1': raise ValueError('Unexpected performance schema')
    sr=int(p['clock']['sample_rate']); n=int(p['clock']['source_frames'])
    events=sorted(p['events'],key=lambda e:(e['start_sample'],e['midi'],e['id']))
    if sr<=0 or n<=0 or (not events and not allow_empty): raise ValueError('Empty or invalid recognition result')
    for e in events:
        if not (0<=int(e['start_sample'])<int(e['end_sample'])<=n and 0<=int(e['midi'])<=127 and math.isfinite(float(e['target_rms_dbfs']))): raise ValueError('Invalid event: '+str(e))
    return sr,n,events

## @brief Handle relaxed.
# @param inst Inst.
# @param root Project or workspace root directory.
# @param events Note event sequence.
# @param source Source input.
# @param other Other.
# @param sr Sample rate in Hz.
# @param n Count or length.
# @param dest Dest.
# @param stats Stats.
def relaxed(inst,root,events,source,other,sr,n,dest,stats):
    rows=inspect_zones(inst,root); sample.cache_clear(); iid=inst['id']; bus=np.zeros((n,2),np.float32)
    supported=set(inst.get('supported_midi') or inst.get('declared_midi') or [])
    pools={}; counters=Counter(); players=[-sr]*4; used_players=set(); flags=[]
    for pitch in {int(e['midi']) for e in events}:
        cover=[r for r in rows if r[0]<=pitch<=r[1] and (r[4] is None or abs(pitch-r[2])<=r[4])]
        pool=cover or rows; dist=min(abs(pitch-r[2]) for r in pool); pools[pitch]=[r for r in pool if abs(pitch-r[2])==dist]
    for e in events:
        a,b,pitch=int(e['start_sample']),int(e['end_sample']),int(e['midi']); dur=b-a
        pool=pools[pitch]; r=pool[counters[pitch]%len(pool)]; counters[pitch]+=1
        shift=abs(pitch-r[2]); stats['max_shift_semitones']=max(stats['max_shift_semitones'],shift)
        stats['outside_zone_notes']+=int(not r[0]<=pitch<=r[1]); stats['outside_supported_notes']+=int(bool(supported) and pitch not in supported)
        stats['over_declared_shift_notes']+=int(r[4] is not None and shift>r[4]); cents=0.; pan=0.
        if iid=='kazoo':
            available=[j for j,t in enumerate(players) if t<=a]
            if not available: players.append(-sr); available=[len(players)-1]
            j=min(available,key=lambda j:players[j]); players[j]=b; used_players.add(j); cents=[-2.5,1.5,-1.,2.5][j%4]; pan=[-.25,-.08,.08,.25][j%4]

        x=sample(r[3],r[2],pitch,sr,cents,n); short=len(x)<dur; stats['short_sample_notes']+=int(short)
        if iid in SUSTAIN:
            stats['loop_extended_notes']+=int(short and len(x)>=32)
            if short and len(x)<32: flags.append('very short sample zero-padded')
            x=sustain(x,dur,sr); fade(x,.004*sr,True); fade(x,.025*sr)
        else:
            x=x[:n-a].copy(); fade(x,.008*sr)
        if iid=='kazoo':
            angle=(pan+1)*math.pi/4; x=x.mean(axis=1,keepdims=True)*np.array([[math.cos(angle),math.sin(angle)]],np.float32)
        elif x.shape[1]==1: x=np.repeat(x,2,axis=1)
        level=rms(x[:min(dur,len(x))]); target=float(e['target_rms_dbfs'])
        if level<1e-10: raise ValueError('Silent sample for '+str(e['id']))
        gain_db=target-db(level); stats['gain_over_24db_notes']+=int(gain_db>24); stats['gain_capped_notes']+=int(gain_db>42)
        x*=10**(min(gain_db,42)/20)
        if iid not in SUSTAIN and len(x)>dur:
            hits=np.flatnonzero(np.max(np.abs(x[dur:]),axis=1)>10**(-55/20)); stop=min(len(x),dur+(int(hits[-1])+1 if len(hits) else 0)+round(.015*sr)); x=x[:stop]; fade(x,.015*sr)
        k=min(len(x),n-a); bus[a:a+k]+=x[:k]; stats['rendered_events']+=1
    src_level,render_level=rms(source),rms(bus)
    if min(src_level,render_level)<1e-10: raise ValueError('Silent source or replacement')
    desired=db(src_level/render_level); correction=min(desired,42.); stats['final_stem_gain_db']=round(correction,3)
    if desired>42: flags.append('final stem correction capped at +42 dB')
    if correction>24: flags.append('final stem gain exceeds +24 dB research guard')
    bus*=10**(correction/20); bus+=other
    peak=float(np.max(np.abs(bus)))
    if not math.isfinite(peak): raise ValueError('Nonfinite rendered audio')
    gain=min(1.,10**(-1/20)/max(peak,1e-12)); bus*=gain; stats['final_mix_gain_db']=round(db(gain),3)
    stats['kazoo_players']=len(used_players) if iid=='kazoo' else 0
    if iid=='kazoo': flags.append('virtual kazoo ensemble with slight detuning and stereo panning')
    if len(inst.get('inspected_views',[]))>1: flags.append('simplified nearest-root/round-robin multi-view selection; native layer allocation bypassed')
    for key,label in [('outside_zone_notes','extended declared sample zones'),('outside_supported_notes','extended supported MIDI range'),('over_declared_shift_notes','exceeded declared per-view pitch shift'),('loop_extended_notes','crossfade sustain extension'),('gain_over_24db_notes','note gain above +24 dB (diagnostic; research guard applies to final correction)'),('gain_capped_notes','note gain capped at +42 dB')]:
        if stats[key]: flags.append('{}: {}'.format(label,stats[key]))
    if stats['short_sample_notes'] and iid not in SUSTAIN: flags.append('sample exhaustion accepted; natural decay before note-off: '+str(stats['short_sample_notes']))
    flags.extend(['Python sample fallback; native spatial/fade/decay processing not reproduced in full','original event pitches and onsets retained; natural tails allowed','whole-mix peak ceiling -1 dBFS'])
    stats['adaptations']='; '.join(dict.fromkeys(flags)); dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp.wav'); sf.write(str(tmp),bus,sr,subtype='PCM_24'); os.replace(tmp,dest)
    sample.cache_clear()

class Report:
    ## @brief Initialize the instance.
    # @param path Filesystem path.
    def __init__(self,path):
        self.path=path; self.rows=[]; self.write()
    ## @brief Add.
    # @param row Row.
    def add(self,row):
        self.rows.append(row); self.write()
    ## @brief Write.
    def write(self):
        tmp=self.path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore'); w.writeheader(); w.writerows(self.rows)
        os.replace(tmp,self.path)

## @brief Handle cell.
# @param x Input value or array.
# @return Result of cell.
def cell(x): return '; '.join(map(str,x)) if isinstance(x,list) else str(x or '')

## @brief Full-timeline, stereo RMS; never normalize a source before measuring.
# @param path Filesystem path.
# @param sr Sample rate in Hz.
# @return Tuple containing the resulting values.
def volume_metrics(path,sr=44100):
    """Full-timeline, stereo RMS; never normalize a source before measuring."""
    x=decode(path,sr)
    return rms(x),len(x)/sr

## @brief Union of recognized note intervals, clipped to the original song timeline.
# @param events Note event sequence.
# @param sr Sample rate in Hz.
# @param song_duration Song duration.
# @return Tuple containing the resulting values.
def note_coverage(events,sr,song_duration):
    """Union of recognized note intervals, clipped to the original song timeline."""
    end_frame=round(song_duration*sr)
    total=0; end=0
    for e in sorted(events,key=lambda e:int(e['start_sample'])):
        a=max(0,min(end_frame,int(e['start_sample'])))
        b=max(a,min(end_frame,int(e['end_sample'])))
        if b>end:
            total+=b-max(a,end); end=b
    return total/sr, min(100.,100*total/max(1,end_frame))

## @brief Encode atomically; only finished MP3s are exposed in song folders.
# @param source Source input.
# @param dest Dest.
def export_mp3(source,dest):
    """Encode atomically; only finished MP3s are exposed in song folders."""
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name('.'+dest.stem+'.tmp.mp3')
    try:
        subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-y','-i',str(source),
                        '-map','0:a:0','-map_metadata','-1','-vn','-ac','2','-ar','44100',
                        '-c:a','libmp3lame','-b:a','320k',str(tmp)],check=True)
        if not tmp.is_file() or tmp.stat().st_size==0: raise RuntimeError('MP3 export is empty')


        try: os.link(tmp,dest)
        except FileExistsError: raise
        except OSError:
            created=False
            try:
                with dest.open('xb') as out:
                    created=True
                    with tmp.open('rb') as src: shutil.copyfileobj(src,out)
            except Exception:
                if created: dest.unlink(missing_ok=True)
                raise
    finally: tmp.unlink(missing_ok=True)

## @brief Handle mp3 destination.
# @param outputs Outputs.
# @param runroot Runroot.
# @param primary Primary.
# @param sid Sid.
# @param iid Iid.
# @return Result of mp3 destination.
def mp3_destination(outputs,runroot,primary,sid,iid):
    folder=outputs/Path(primary).stem

    if folder.name.casefold()=='_runs': raise ValueError('Song basename _runs is reserved for work logs')
    ## @brief Handle short label.
    # @param value Value to process.
    # @param limit Maximum permitted value or count.
    # @return Result of short label.
    def short_label(value,limit):
        name=safe(value)
        return name if len(name)<=limit else name[:limit-9]+'_'+name[-8:]
    label=short_label(sid,72)+'__to_'+short_label(iid,64)+'__'+hashlib.sha256(primary.encode()).hexdigest()[:8]

    return folder/(label+'__'+runroot.name+'.mp3')

## @brief Handle digest.
# @param path Filesystem path.
# @param size Size.
# @param mtime Mtime.
# @return Result of digest.
@lru_cache(maxsize=4096)
def _digest(path,size,mtime):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

## @brief Compute the SHA-256 fingerprint of a file.
# @param path Filesystem path.
# @return Hexadecimal SHA-256 digest.
def digest(path):
    path=Path(path); st=path.stat()
    return _digest(str(path.resolve()),st.st_size,st.st_mtime_ns)

## @brief Write a JSON document to the specified destination.
# @param path Filesystem path.
# @param obj Object to process.
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); os.replace(tmp,path)

## @brief Handle quarantine.
# @param path Filesystem path.
def quarantine(path):
    if path.exists():
        target=path.with_name(path.name+'.invalid_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        path.rename(target); print('Retained invalid checkpoint:',target,flush=True)

## @brief Handle candidate stems.
# @param inputs Inputs.
# @param primary Primary.
# @return Result of candidate stems.
def candidate_stems(inputs,primary):

    if Path(primary).parent!=Path('.'): return []
    stemroot=inputs/'stems'; name=Path(primary).stem.casefold()
    if not stemroot.is_dir(): return []
    hits=[]
    for p in stemroot.iterdir():
        if p.is_file() and p.suffix.lower() in AUDIO and p.stem.casefold().startswith(name): hits.append(p)
        elif p.is_dir() and p.name.casefold().startswith(name):
            hits.extend(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in AUDIO)
    return sorted(x.relative_to(inputs).as_posix() for x in hits)

## @brief Handle input snapshot.
# @param inputs Inputs.
# @param primary Primary.
# @return Mapping containing the computed records.
def input_snapshot(inputs,primary):
    return {k:digest(inputs/k) for k in [primary]+candidate_stems(inputs,primary)}

DEMUCS_FOUR={'bass','drums','other','vocals'}
DEMUCS_SIX=DEMUCS_FOUR|{'guitar','piano'}

## @brief Look only in song-associated Demucs directories, never arbitrary audio outputs.
# @param outputs Outputs.
# @param primary Primary.
# @param snapshot Snapshot.
# @return Iterator over the generated values.
def cache_folders(outputs,primary,snapshot):
    """Look only in song-associated Demucs directories, never arbitrary audio outputs."""
    name=Path(primary).stem.casefold(); song=outputs/Path(primary).stem

    roots=[(song/'demucs',True),(song/'separation',True),(outputs/'demucs',True)]
    for old in sorted((outputs/'_runs').glob('run_*'),reverse=True):
        work=old/safe(primary)
        if not work.is_dir(): continue

        try:
            marker=load(work/'input_snapshot.json')
            if marker.get(primary)!=snapshot[primary]: continue
        except (OSError,ValueError,TypeError): pass
        try:
            oldroute=load(work/'route'/'route.json')
            if oldroute.get('original',{}).get('sha256') not in (None,snapshot[primary]): continue
        except (OSError,ValueError,TypeError): pass
        roots.extend((work/x,True) for x in ('route/demucs','route/separation','demucs','separation'))
    seen=set()
    for base,scoped in roots:
        if not base.is_dir(): continue

        for folder in [base]+sorted((d for d in base.rglob('*') if d.is_dir()),key=str):
            rel=folder.relative_to(base).parts
            named=any(part.casefold()==name for part in rel)
            flat=scoped and (not rel or all(re.fullmatch(r'(?:htdemucs|mdx|demucs)[a-z0-9_-]*',part,re.I) for part in rel))
            if not (named or flat): continue
            key=folder.resolve()
            if key not in seen:
                seen.add(key); yield folder

## @brief Handle complete demucs set.
# @param folder Folder.
# @return Result of complete demucs set.
def complete_demucs_set(folder):
    stems={}
    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() not in AUDIO: continue
        key=p.stem.casefold()
        if key not in DEMUCS_SIX: continue
        if key in stems: return None
        stems[key]=p
    six_model=any('6s' in part.casefold() for part in folder.parts)
    if set(stems)==DEMUCS_SIX or (set(stems)==DEMUCS_FOUR and not six_model): return stems
    return None

## @brief Find demucs cache.
# @param outputs Outputs.
# @param inputs Inputs.
# @param primary Primary.
# @param snapshot Snapshot.
# @return Tuple containing the resulting values.
def find_demucs_cache(outputs,inputs,primary,snapshot):
    if Path(primary).parent!=Path('.') or len(snapshot)>1: return None
    original=None
    for folder in cache_folders(outputs,primary,snapshot):
        try:
            stems=complete_demucs_set(folder)
            if not stems: continue


            if original is None: original=decode(inputs/primary,44100)
            total=np.zeros_like(original)
            for path in stems.values(): total+=fit(decode(path,44100),len(original),44100,path)
            a=rms(original); b=rms(total)
            similarity=float(np.einsum('ij,ij->',original,total,dtype=np.float64))/max(1e-30,original.size*a*b)
            if min(a,b)<=1e-10 or similarity<.8:
                print('Ignore Demucs cache (source sum does not match input):',folder,flush=True); continue
            return folder,stems
        except (OSError,ValueError,subprocess.SubprocessError) as e:
            print('Ignore unusable Demucs cache:',folder,e,flush=True)
    return None

## @brief Give main-branch prepare a private input tree; never move or write user files.
# @param work Work.
# @param inputs Inputs.
# @param primary Primary.
# @param snapshot Snapshot.
# @param cache Cache.
# @return Result of stage demucs.
def stage_demucs(work,inputs,primary,snapshot,cache):
    """Give main-branch prepare a private input tree; never move or write user files."""
    folder,stems=cache; stage=work/'cached_demucs_input'; staged=stage/'stems'/Path(primary).stem
    staged.mkdir(parents=True,exist_ok=False)
    ## @brief Copy.
    # @param source Source input.
    # @param dest Dest.
    def copy(source,dest):

        shutil.copy2(source,dest)
    copy(inputs/primary,stage/primary)
    records=[]
    for label,source in sorted(stems.items()):
        target=staged/(label+source.suffix.lower()); copy(source,target)
        records.append({'source':str(source.resolve()),'staged':str(target),'sha256':digest(target)})
    write_json(work/'demucs_cache.json',{'folder':str(folder.resolve()),'primary_sha256':snapshot[primary],'stems':records})
    return stage

## @brief Handle route valid.
# @param path Filesystem path.
# @param inputs Inputs.
# @param primary Primary.
# @param root Project or workspace root directory.
# @param snapshot Snapshot.
# @return True if the condition is satisfied; otherwise false.
def route_valid(path,inputs,primary,root,snapshot):
    try:
        r=load(path); work=path.parent.parent; original=r['original']; original_path=resolve(original['path'],root)
        stage_marker=work/'demucs_cache.json'
        expected_root=inputs
        if stage_marker.exists():
            meta=load(stage_marker); expected_root=(work/'cached_demucs_input').resolve()
            if len(snapshot)!=1 or meta['primary_sha256']!=snapshot[primary]: return False
            for x in meta['stems']:
                if digest(x['staged'])!=x['sha256']: return False
                external=Path(x['source'])
                if external.exists() and digest(external)!=x['sha256']: return False
        if r.get('schema')!='music.stem-route/1' or r.get('status')!='complete' or Path(r['input_root']).resolve()!=expected_root or r['case']['primary']!=primary: return False
        if original_path!=(expected_root/primary).resolve() or original.get('sha256')!=snapshot[primary] or digest(original_path)!=snapshot[primary]: return False
        for x in r['sources']:
            if x.get('sha256')!=digest(resolve(x['path'],root)): return False
        if not r['sources']: return False
        if stage_marker.exists():
            if not r['case'].get('requires_reintegration') or Counter(x['sha256'] for x in r['sources'])!=Counter(x['sha256'] for x in meta['stems']): return False
        source_sum=r.get('source_sum')
        if source_sum and source_sum.get('path') and source_sum.get('sha256')!=digest(resolve(source_sum['path'],root)): return False
        marker=work/'input_snapshot.json'
        if marker.exists(): return load(marker)==snapshot

        return set(r['case'].get('matched_stems',[]))==set(snapshot)-{primary}
    except (OSError,ValueError,KeyError,TypeError): return False


## @brief Handle existing work.
# @param outputs Outputs.
# @param inputs Inputs.
# @param primary Primary.
# @param root Project or workspace root directory.
# @param snapshot Snapshot.
# @return Result of existing work.
def existing_work(outputs,inputs,primary,root,snapshot):
    matches=[]
    for old in sorted((outputs/'_runs').glob('run_*'),reverse=True):
        work=old/safe(primary); path=work/'route'/'route.json'
        if route_valid(path,inputs,primary,root,snapshot): matches.append(work)

    return sorted(matches,key=lambda w:len(list(w.glob('targets/*/recognition/performance.json'))),reverse=True)

## @brief Handle checkpoint.
# @param path Filesystem path.
# @param validator Validator.
# @param command Subprocess command and arguments.
# @param log Log destination.
# @param root Project or workspace root directory.
# @param cleanup Cleanup.
# @param reused Reused.
# @param label Display label.
def checkpoint(path,validator,command,log,root,cleanup,reused,label):
    ## @brief Handle valid.
    # @return Result of valid.
    def valid():
        try: return validator(load(path))
        except (OSError,ValueError,KeyError,TypeError): return False
    if valid():
        print('Reuse:',label,path,flush=True); reused.append(label); return
    quarantine(cleanup)
    run(command,log,root)
    if not valid(): raise ValueError('Missing or invalid '+label+' checkpoint: '+str(path))

## @brief Retrieve or compute cached volume.
# @param path Filesystem path.
# @param cache Cache.
# @param reused Reused.
# @param label Display label.
# @return Tuple containing the resulting values.
def cached_volume(path,cache,reused,label):
    fingerprint=digest(path)
    try:
        m=load(cache)
        if m['sha256']==fingerprint and math.isfinite(m['rms']) and m['rms']>=0 and math.isfinite(m['duration']) and m['duration']>0:
            reused.append(label); return m['rms'],m['duration']
    except (OSError,ValueError,KeyError,TypeError): pass
    level,duration=volume_metrics(path)
    write_json(cache,{'sha256':fingerprint,'rms':level,'duration':duration}); return level,duration

## @brief Handle selection valid.
# @param s S.
# @param routepath Routepath.
# @param sid Sid.
# @param source Source input.
# @param root Project or workspace root directory.
# @return True if the condition is satisfied; otherwise false.
def selection_valid(s,routepath,sid,source,root):
    return (s.get('schema')=='music.stem-selection/1' and s.get('selected_id')==sid
        and s.get('route_sha256')==digest(routepath) and s['audio'].get('source_sha256')==source.get('sha256')
        and s['audio'].get('prepared_sha256')==digest(resolve(s['recognition_audio'],root)))

## @brief Handle performance valid.
# @param p Path or input value.
# @param sel Sel.
# @return True if the condition is satisfied; otherwise false.
def performance_valid(p,sel):
    validate_performance(p,allow_empty=True)
    return p['source']['sha256']==load(sel)['audio']['prepared_sha256']

## @brief Handle compatibility valid.
# @param c C.
# @param perf Perf.
# @param inventory Inventory.
# @return True if the condition is satisfied; otherwise false.
def compatibility_valid(c,perf,inventory):
    return (c.get('schema')=='music.instrument-compatibility/1' and c.get('performance_sha256')==digest(perf)
        and c.get('registry_sha256')==inventory.get('registry_sha256') and isinstance(c['instruments'],list)
        and {i['id'] for i in c['instruments']}=={i['id'] for i in inventory['instruments']})

## @brief Handle valid mp3.
# @param path Filesystem path.
# @param duration Duration of the relevant input or event.
# @return True if the condition is satisfied; otherwise false.
def valid_mp3(path,duration):
    try:
        if not path.is_file() or path.stat().st_size==0: return False
        audio=decode(path,44100)
        return abs(len(audio)/44100-duration)<=.075
    except (OSError,ValueError,subprocess.SubprocessError): return False

## @brief Handle previous rows.
# @param outputs Outputs.
# @return Result of previous rows.
def previous_rows(outputs):
    rows={}
    for path in sorted((outputs/'_runs').glob('run_*/swap_compatibility.csv')):
        try:
            with path.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    if row.get('render_status') in ('rendered','reused_existing') and row.get('output'):
                        if row.get('native_log') and not row['native_log'].startswith('_runs/'):
                            row['native_log']=str((path.parent/row['native_log']).relative_to(outputs))
                        rows[row['output']]=row
        except (OSError,csv.Error): continue
    return rows

## @brief Handle reusable mp3.
# @param dest Dest.
# @param outputs Outputs.
# @param primary Primary.
# @param sid Sid.
# @param iid Iid.
# @param history History.
# @param duration Duration of the relevant input or event.
# @return Result of reusable mp3.
def reusable_mp3(dest,outputs,primary,sid,iid,history,duration):


    rel=str(dest.relative_to(outputs)); prior=history.get(rel,{})
    if not dest.exists(): return None
    if prior and (prior.get('input'),prior.get('source'),prior.get('instrument'))!=(primary,sid,iid):
        raise ValueError('Existing MP3 report identity mismatch: '+str(dest))
    if not valid_mp3(dest,duration):
        quarantine(dest); return None
    return prior

## @brief Process source.
# @param args Arguments for the operation.
# @param root Project or workspace root directory.
# @param app App.
# @param renderer Native renderer executable or renderer interface.
# @param runroot Runroot.
# @param routepath Routepath.
# @param route Input routing record or routing mode.
# @param source Source input.
# @param inventory Inventory.
# @param report Report.
# @param primary Primary.
# @param outputs Outputs.
# @param mix_level Mix level.
# @param song_duration Song duration.
# @param history History.
# @param route_reused Route reused.
# @param mix_reused Mix reused.
# @param previous_work Previous work.
def process_source(args,root,app,renderer,runroot,routepath,route,source,inventory,report,primary,outputs,mix_level,song_duration,history,route_reused,mix_reused,previous_work):
    sid=source['id']; routekind=route.get('route',''); base={'input':primary,'source':sid,'route':routekind}
    work=routepath.parent.parent/'targets'/safe(sid); work.mkdir(parents=True,exist_ok=True)
    sel=work/'selected'/'selection.json'; perf=work/'recognition'/'performance.json'; comp=work/'compatibility.json'
    reused=(['route'] if route_reused else [])+(['mix_volume'] if mix_reused else [])
    base['checkpoint_dir']=str(work.relative_to(outputs))
    marker=routepath.parent.parent/'demucs_cache.json'
    if marker.is_file():
        base.update(stem_origin='cached_demucs',demucs_cache_dir=load(marker)['folder']); reused.append('demucs_stems')
    elif routekind=='author_stems': base['stem_origin']='standalone_input'
    elif route.get('case',{}).get('requires_demucs') or 'demucs' in routekind.casefold():
        base['stem_origin']='existing_demucs_route' if route_reused else 'new_demucs'
        if route_reused: reused.append('demucs_stems')
    else: base['stem_origin']='original_input'
    ## @brief Handle record.
    # @param row Row.
    def record(row):
        report.add(dict(row,reused_steps='; '.join(reused+(['mp3'] if row.get('render_status')=='reused_existing' else []))))
    base.update(stem_viability='not_evaluated',volume_check='not_evaluated',note_density_check='not_evaluated',
                mix_rms_dbfs=round(db(mix_level),6),song_duration_seconds=round(song_duration,6),
                min_relative_rms_db=args.min_relative_rms_db,min_note_density_pct=args.min_note_density_pct)
    try:
        stem_level,_=cached_volume(resolve(source['path'],root),work/'stem_volume.json',reused,'stem_volume')
        relative=db(stem_level)-db(mix_level)
        base.update(stem_rms_dbfs=round(db(stem_level),6),stem_relative_rms_db=round(relative,6))
        if stem_level<=0 or mix_level<=0 or relative<args.min_relative_rms_db:
            reason='silent source' if stem_level<=0 else ('silent original mix; relative volume undefined' if mix_level<=0 else 'stem RMS below minimum relative to original mix')
            base.update(stem_viability='not_viable',volume_check='failed',viability_reason=reason)
            record(dict(base,compatibility='not_evaluated',render_status='stem_not_viable')); return
        base['volume_check']='passed'
        checkpoint(sel,lambda x:selection_valid(x,routepath,sid,source,root),[sys.executable,app,'select',routepath,sid,sel.parent,'--confirm-isolated','--confirm-stem-set'],work/'select.log',root,sel.parent,reused,'selection')
        checkpoint(perf,lambda x:performance_valid(x,sel),[sys.executable,app,'recognize',sel,perf.parent],work/'recognize.log',root,perf.parent,reused,'recognition')
        sr,n,events=validate_performance(load(perf),allow_empty=True)
        coverage,density=note_coverage(events,sr,song_duration)
        base.update(event_count=len(events),note_coverage_seconds=round(coverage,6),note_density_pct=round(density,6))
        if not events or density<args.min_note_density_pct:
            base.update(stem_viability='not_viable',note_density_check='failed',viability_reason='no recognized notes' if not events else 'recognized note coverage below minimum')
            record(dict(base,compatibility='not_evaluated',render_status='stem_not_viable')); return
        base.update(stem_viability='viable',note_density_check='passed')
        checkpoint(comp,lambda x:compatibility_valid(x,perf,inventory),[sys.executable,app,'screen',perf,comp,'--include-optional'],work/'screen.log',root,comp,reused,'compatibility')
        compat=load(comp); byid={i['id']:i for i in compat['instruments']}
        reintegrate=bool(route['case']['requires_reintegration'])
    except Exception as e:
        record(dict(base,compatibility='not_evaluated',render_status='source_failed',error=str(e))); return
    audio_cache=None; audio_error=None
    for inst in inventory['instruments']:
        iid=inst['id']; c=byid.get(iid,{}); raw=c.get('status','not_reported'); row=dict(base,instrument=iid,instrument_name=inst.get('name',''),research_status=raw,research_reasons=cell(c.get('reasons')),research_warnings=cell(c.get('warnings')),event_count=len(events))
        if iid in args.exclude or (args.instrument and iid not in args.instrument):
            record(dict(row,compatibility='not_attempted',render_status='excluded')); continue
        native_error=''; dest=mp3_destination(outputs,routepath.parent.parent.parent,primary,sid,iid); wav=work/'audio'/(safe(iid)+'.wav'); native=work/'native'/safe(iid)
        try:
            prior=None; existing_dest=dest
            for candidate in dict.fromkeys([dest]+[mp3_destination(outputs,w.parent,primary,sid,iid) for w in previous_work]):
                prior=reusable_mp3(candidate,outputs,primary,sid,iid,history,n/sr)
                if prior is not None: existing_dest=candidate; break
            if prior is not None:
                dest=existing_dest
                print('Reuse MP3:',dest,flush=True)

                original={k:v for k,v in prior.items() if k in FIELDS and v!=''}
                original.update(base)
                original.update(instrument=iid,instrument_name=inst.get('name',''),output=str(dest.relative_to(outputs)),render_status='reused_existing')
                if not prior:
                    original.update(compatibility='not_evaluated',backend='',resume_note='Existing valid MP3 without historical CSV row; original adaptations unknown')
                else: original['resume_note']='Existing MP3 validated; historical rendering classification retained'
                record(original); continue
        except Exception as e:
            record(dict(row,compatibility='not_rendered',render_status='failed',error=str(e))); continue
        if inst.get('status')!='ready' or not inst.get('inspected_views'):
            record(dict(row,compatibility='unavailable',render_status='not_rendered',error='Registry status: '+str(inst.get('status'))+'; no usable sampled backend or bank.')); continue
        if raw=='compatible' and renderer and renderer.is_file():
            try:
                log=work/'logs'/(safe(iid)+'_native.log'); row['native_log']=str(log.relative_to(outputs))
                ## @brief Handle native output.
                # @return Result of native output.
                def native_output():
                    p=final_audio(native,reintegrate); info=sf.info(str(p))
                    if info.frames<=0 or abs(info.duration-n/sr)>.075: raise ValueError('Native output duration does not align with performance')
                    fit(decode(p,sr),n,sr,p); return p
                try:
                    marker=native/'standalone_native_checkpoint.json'
                    p=native_output()
                    if marker.exists():
                        if load(marker)!={'performance_sha256':digest(perf),'registry_sha256':inventory.get('registry_sha256'),'wav_sha256':digest(p)}: raise ValueError('Stale native WAV')
                    elif not {'selection','recognition','compatibility'}.issubset(reused): raise ValueError('Unverified legacy native WAV after upstream rebuild')
                    row['resume_note']='Existing native WAV reused for MP3 export'
                except Exception:
                    quarantine(native)
                    run([sys.executable,app,'swap',sel,perf,renderer,native,'--instrument',iid,'--include-optional'],log,root)
                    p=native_output()
                    write_json(native/'standalone_native_checkpoint.json',{'performance_sha256':digest(perf),'registry_sha256':inventory.get('registry_sha256'),'wav_sha256':digest(p)})
                try: export_mp3(p,dest)
                except Exception as e:
                    record(dict(row,compatibility='not_rendered',render_status='failed',backend='main_branch_native',error='MP3 export failed; native WAV retained: '+str(e))); continue
                record(dict(row,compatibility='fully_compatible',render_status='rendered',backend='main_branch_native',output=str(dest.relative_to(outputs)),max_shift_semitones=c.get('max_sample_shift_semitones',''),adaptations='None beyond native main-branch policy')); continue
            except Exception as e: native_error=str(e)
        elif raw=='compatible': native_error='Native renderer not found; fallback used'

        stats={k:0 for k in ('rendered_events','max_shift_semitones','outside_zone_notes','outside_supported_notes','over_declared_shift_notes','short_sample_notes','loop_extended_notes','gain_over_24db_notes','gain_capped_notes')}
        try:
            try:
                saved=load(wav.with_suffix('.json'))
                if saved['performance_sha256']!=digest(perf) or saved['registry_sha256']!=inventory.get('registry_sha256') or saved['wav_sha256']!=digest(wav): raise ValueError('Stale fallback WAV')
                fit(decode(wav,sr),n,sr,wav); stats.update(saved['stats'])
            except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError): saved=None
            if saved is not None:
                export_mp3(wav,dest)
                record(dict(row,**stats,compatibility='partially_compatible',render_status='rendered',backend='standalone_relaxed',output=str(dest.relative_to(outputs)),error=native_error,resume_note='Existing fallback WAV reused for MP3 export')); continue
            if audio_error: raise RuntimeError(audio_error)
            if audio_cache is None:
                try:
                    selection=load(sel); target=resolve(selection['recognition_audio'],root)
                    x=fit(decode(target,sr),n,sr,target); other=np.zeros_like(x)
                    if reintegrate:
                        for s in route['sources']:
                            if s['id']!=sid: other+=fit(decode(resolve(s['path'],root),sr),n,sr,s['path'])
                    audio_cache=(x,other)
                except Exception as e: audio_error=str(e); raise
            relaxed(inst,root,events,*audio_cache,sr,n,wav,stats)
            write_json(wav.with_suffix('.json'),{'performance_sha256':digest(perf),'registry_sha256':inventory.get('registry_sha256'),'wav_sha256':digest(wav),'stats':stats})
            export_mp3(wav,dest)
            record(dict(row,**stats,compatibility='partially_compatible',render_status='rendered',backend='standalone_relaxed',output=str(dest.relative_to(outputs)),error=native_error))
        except Exception as e:
            record(dict(row,**stats,compatibility='not_rendered',render_status='failed',backend='standalone_relaxed',error='; '.join(filter(None,[native_error,str(e)]))))
        finally:
            sample.cache_clear()
            if dest.is_file():
                wav.unlink(missing_ok=True); wav.with_suffix('.json').unlink(missing_ok=True)

## @brief Execute the command-line entry point.
# @return Process exit status.
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--input-root',type=Path,default=Path('standalone_input')); ap.add_argument('--output-root',type=Path,default=Path('standalone_output'))
    ap.add_argument('--renderer',type=Path); ap.add_argument('--input',action='append',help='Exact relative primary path; repeat to restrict batch')
    ap.add_argument('--stem',action='append',help='Track name, e.g. other or piano (case-insensitive, no path or extension needed); repeat to restrict targets')
    ap.add_argument('--instrument',action='append',help='Repeat to restrict destinations'); ap.add_argument('--exclude',action='append',default=[],help='Repeat to exclude destination IDs')
    ap.add_argument('--min-relative-rms-db',type=float,default=-30.,help='Minimum full-timeline stem RMS relative to mix (dB; default -30)')
    ap.add_argument('--min-note-density-pct',type=float,default=10.,help='Minimum union of recognized note durations as percent of song (default 10)')
    args=ap.parse_args()
    if not math.isfinite(args.min_relative_rms_db) or args.min_relative_rms_db>0: ap.error('--min-relative-rms-db must be finite and <= 0')
    if not math.isfinite(args.min_note_density_pct) or not 0<=args.min_note_density_pct<=100: ap.error('--min-note-density-pct must be between 0 and 100')
    root=args.root.resolve(); inputs=resolve(args.input_root,root); outputs=resolve(args.output_root,root)
    if inputs==outputs or inputs in outputs.parents or outputs in inputs.parents: raise ValueError('Input and output roots must be separate, non-nested directories')
    if not inputs.is_dir(): raise ValueError('Create input directory: '+str(inputs))
    if not shutil.which('ffmpeg'): raise RuntimeError('ffmpeg not found on PATH')
    app=root/'scripts'/'application.py'; renderer=choose_renderer(root,args.renderer)
    if not app.is_file(): raise FileNotFoundError(app)
    if '--input-root' not in helptext(app,'prepare',root): raise RuntimeError('Installed prepare command does not advertise --input-root; refusing to use audio_input as fallback.')
    found=primaries(inputs); chosen=args.input or found
    if not chosen: raise ValueError('No supported root or single_instrument_song files found')
    if set(chosen)-set(found): raise ValueError('Unknown exact primary paths: '+str(set(chosen)-set(found)))

    outputs.mkdir(parents=True,exist_ok=True); runroot=outputs/'_runs'/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'); runroot.mkdir(parents=True)
    history=previous_rows(outputs)
    report=Report(runroot/'swap_compatibility.csv'); invpath=runroot/'instruments.json'

    run([sys.executable,app,'instruments',invpath],runroot/'inventory.log',root); inventory=load(invpath)
    ids={i['id'] for i in inventory['instruments']}; unknown=(set(args.instrument or [])|set(args.exclude))-ids
    if unknown: raise ValueError('Unknown destination IDs: '+str(unknown))
    for primary in dict.fromkeys(chosen):
        try:
            snapshot=input_snapshot(inputs,primary)
            previous_work=existing_work(outputs,inputs,primary,root,snapshot); route_reused=bool(previous_work)
            work=previous_work[0] if route_reused else runroot/safe(primary)
            routepath=work/'route'/'route.json'
            if route_reused: print('Reuse route:',routepath,flush=True)
            else:
                cache=find_demucs_cache(outputs,inputs,primary,snapshot)
                prepare_root=inputs
                if cache:
                    print('Reuse separated Demucs stems:',cache[0],flush=True)
                    prepare_root=stage_demucs(work,inputs,primary,snapshot,cache)
                run([sys.executable,app,'prepare',primary,routepath.parent,'--input-root',prepare_root],work/'prepare.log',root)
            write_json(work/'input_snapshot.json',snapshot)
            route=load(routepath)
            if route.get('status')!='complete': raise RuntimeError('Route not complete: '+str(route.get('status'))+'; see route.json')
            if not route_valid(routepath,inputs,primary,root,snapshot): raise RuntimeError('Route failed source/checkpoint validation; see route.json')
            if route['case']['primary']!=primary: raise RuntimeError('Route primary mismatch')
            sources=route['sources']; selected=select_stem_sources(sources,args.stem,primary)
            if not selected: raise ValueError('Route has no selectable sources')
            if args.stem: print('Resolved stem selection:', ', '.join(s['id'] for s in selected),flush=True)
            mix_steps=[]
            mix_level,song_duration=cached_volume(resolve(route['original']['path'],root),work/'mix_volume.json',mix_steps,'mix_volume')
            for source in selected:


                target_routepath,target_route,target_source=routepath,route,source
                for prior_work in [work]+[w for w in previous_work if w!=work]:
                    rp=prior_work/'route'/'route.json'; rr=load(rp)
                    ss=next((x for x in rr['sources'] if x['id']==source['id'] and x['sha256']==source['sha256']),None)
                    if ss is None: continue
                    tw=prior_work/'targets'/safe(source['id']); sp=tw/'selected'/'selection.json'; pp=tw/'recognition'/'performance.json'
                    try:
                        if selection_valid(load(sp),rp,source['id'],ss,root) and performance_valid(load(pp),sp):
                            target_routepath,target_route,target_source=rp,rr,ss; break
                    except (OSError,ValueError,KeyError,TypeError): pass
                process_source(args,root,app,renderer,runroot,target_routepath,target_route,target_source,inventory,report,primary,outputs,mix_level,song_duration,history,route_reused,bool(mix_steps),previous_work)
        except Exception as e: report.add({'input':primary,'compatibility':'not_evaluated','render_status':'input_failed','error':str(e)})
    print('MP3 song folders:',outputs,flush=True); print('CSV and work logs:',runroot,flush=True); print('Status counts:',dict(Counter(r['render_status'] for r in report.rows)),flush=True)
    return int(any(r['render_status'] in ('failed','source_failed','input_failed') for r in report.rows))

if __name__=='__main__':
    try: sys.exit(main())
    except (Exception,KeyboardInterrupt) as e: sys.exit('ERROR: '+str(e))
