"""Selected research backends, one input stem, no score or reference access."""
import argparse,csv,hashlib,json,math,subprocess,time,warnings,sys
from pathlib import Path
import numpy as np
import soundfile as sf
if __package__:
    from .amplitude import guided_events
else:
    from amplitude import guided_events
HERE=Path(__file__).resolve().parent
MODEL_SHA='2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec'
## @brief Compute the SHA-256 fingerprint of a file.
# @param p Path or input value.
# @return Hexadecimal SHA-256 digest.
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
## @brief Handle dump.
# @param p Path or input value.
# @param o O.
def dump(p,o):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(o,indent=2,allow_nan=False));q.replace(p)
## @brief Handle canonical.
# @param es Es.
# @param n Count or length.
# @return Tuple containing the resulting values.
def canonical(es,n):
    out=[];seen=set();duplicates=0;clipped=0
    for e in sorted(es,key=lambda v:(v['start'],v['midi'],v['end'])):
        a,b=float(e['start']),float(e['end']);m=int(e['midi'])
        if not math.isfinite(a+b) or not 0<=a<b or m!=e['midi'] or not 0<=m<=127:raise ValueError('Invalid event')
        if a>=n/44100:clipped+=1;continue
        if b>n/44100:b=n/44100;clipped+=1
        k=(m,a,b)
        if k in seen:duplicates+=1;continue
        seen.add(k);s,t=round(a*44100),round(b*44100)
        if not 0<=s<t<=n:raise ValueError('Event collapsed in source sample clock')
        out.append(dict(id='note_%06d'%len(out),midi=m,start=a,end=b,start_sample=s,end_sample=t))
    return out,dict(exact_duplicates=duplicates,boundary_events=clipped)
## @brief Handle muscriptor.
# @param src Source input.
# @param out Output destination.
# @param info Info.
# @return Tuple containing the resulting values.
def muscriptor(src,out,info):
    import torch,importlib.metadata as md
    from muscriptor import TranscriptionModel
    from huggingface_hub import hf_hub_download
    if __package__:
        from .ms_stream import decode_stream,event_dict
    else:
        from ms_stream import decode_stream,event_dict
    if md.version('muscriptor')!='0.4.0' or not torch.cuda.is_available():raise RuntimeError('Requires existing MuScriptor 0.4.0 CUDA environment')
    meta=json.loads((HERE/'ms_model.json').read_text());w=Path(hf_hub_download(meta['repo'],'model.safetensors',revision=meta['revision'],local_files_only=True));c=Path(hf_hub_download(meta['repo'],'config.json',revision=meta['revision'],local_files_only=True))
    if sha(w)!=meta['weights_sha256'] or sha(c)!=meta['config_sha256']:raise RuntimeError('Pinned model mismatch')
    model=TranscriptionModel.load_model(w,device='cuda',dtype='float32');torch.cuda.synchronize()
    x,sr=sf.read(src,dtype='float32',always_2d=True);chunks=math.ceil(len(x)/(5*sr));x=np.pad(x,((0,chunks*5*sr-len(x)),(0,0)));audio=(torch.from_numpy(np.ascontiguousarray(x.T)),sr);del x
    raw=out/'raw_events.jsonl';start=time.monotonic()
    ## @brief Handle progress.
    # @param n Count or length.
    # @param total Total.
    def progress(n,total):
        elapsed=time.monotonic()-start;print(f'[{n}/{total}] elapsed {elapsed:.1f}s | ETA {elapsed*(total-n)/max(n,1):.1f}s',flush=True)
    with raw.open('w') as f,torch.inference_mode(),warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ## @brief Handle stream.
        # @return Iterator over the generated values.
        def stream():
            for event in model.transcribe(audio,use_sampling=False,cfg_coef=1.,instruments=None,batch_size=1,no_eos_is_ok=True,beam_size=1,prelude_forcing=True):
                r=event_dict(event);f.write(json.dumps(r,allow_nan=False)+'\n');yield r
        es,excluded=decode_stream(stream(),info.frames/info.samplerate,chunks,progress)
    torch.cuda.synchronize();ws=[str(w.message) for w in caught]
    dump(out/'excluded.json',excluded)
    for w in ws:print('WARNING:',w,flush=True)
    return es,dict(model=meta,warnings=ws,token_limit_warnings=sum('did not emit EOS' in w for w in ws),stream_exclusions=len(excluded),stream_degraded=bool(any('did not emit EOS' in w for w in ws) or any(e['reason']=='reversed_interval' for e in excluded)))
## @brief Handle native path.
# @param p Path or input value.
# @param exe Exe.
# @return Result of native path.
def native_path(p,exe):
    return subprocess.check_output(['wslpath','-w',str(p.resolve())],text=True).strip() if exe.suffix.lower()=='.exe' and sys.platform!='win32' else str(p.resolve())
## @brief Handle basicpitch.
# @param src Source input.
# @param out Output destination.
# @param info Info.
# @param exe Exe.
# @param model Model.
# @return Tuple containing the resulting values.
def basicpitch(src,out,info,exe,model):
    from scipy.signal import resample_poly
    if __package__:
        from .bp_decode import load_evidence,decode
        from . import cfp
    else:
        from bp_decode import load_evidence,decode
        import cfp
    if not exe or not model:raise ValueError('Basic Pitch + CFP requires explicit --bp-exe and --bp-model')
    if sha(model)!=MODEL_SHA:raise ValueError('Basic Pitch model hash mismatch')
    if subprocess.check_output([str(exe),'--timing-clock-version'],text=True).strip()!='i332-window-clock-v3-verified':raise ValueError('Unverified Basic Pitch clock')
    x,sr=sf.read(src,dtype='float32',always_2d=True);wav=out/'input.wav';sf.write(wav,x,sr,subtype='PCM_16' if info.subtype=='PCM_16' else 'FLOAT');raw=out/'native';raw.mkdir()
    cmd=[str(exe),native_path(wav,exe),native_path(raw,exe),'--detector','basicpitch','--model',native_path(model,exe),'--first-pitch','21','--last-pitch','108','--max-polyphony','12','--max-stems','1','--neural-decoder','hysteresis','--export-neural-evidence','on','--frame-threshold','0.30','--onset-threshold','0.50','--continuation-threshold','0.14','--neural-gap-frames','3','--neural-min-duration-ms','127.7']
    subprocess.run(cmd,check=True)
    dur=info.frames/sr;a,b=load_evidence(raw/'neural_evidence.csv',dur);es=decode(a,b,dur,(.50,.65,.14,3,127.7));es=[dict(id=i,**e) for i,e in enumerate(es)]
    mono=resample_poly(x.mean(axis=1),1,2).astype(np.float32);centers=np.arange(0,len(mono),cfp.HOP);fs=[];acs=[]
    for i in range(0,len(centers),cfp.CHUNK):
        f,ac=cfp.frame_features(mono,centers[i:i+cfp.CHUNK]);fs.append(f);acs.append(ac);print(f'CFP {min(i+cfp.CHUNK,len(centers))}/{len(centers)} frames',flush=True)
    ev=cfp.evidence(es,np.concatenate(fs),np.concatenate(acs),centers/cfp.SR);drop={r['id'] for r in ev if cfp.decision(r,cfp.POLICIES['cfp_strong_all'])=='exclude'};dump(out/'cfp_evidence.json',ev)
    return [e for e in es if e['id'] not in drop],dict(model_sha256=sha(model),exe_sha256=sha(exe),cfp_policy='cfp_strong_all',excluded=len(drop),before_cfp=len(es))
## @brief Execute the command-line entry point.
def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--backend',choices=['muscriptor','basicpitch-cfp'],default='muscriptor');p.add_argument('--bp-exe',type=Path);p.add_argument('--bp-model',type=Path);a=p.parse_args();src=a.source.resolve(strict=True);info=sf.info(src)
    if info.samplerate!=44100 or info.channels not in (1,2) or not info.frames:raise ValueError('Expected 44.1 kHz mono/stereo stem')
    a.out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();es,rep=muscriptor(src,a.out,info) if a.backend=='muscriptor' else basicpitch(src,a.out,info,a.bp_exe,a.bp_model);elapsed=time.perf_counter()-start
    rows,diag=canonical(es,info.frames);rows=guided_events(src,rows);dump(a.out/'events.json',rows)
    with (a.out/'events.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','midi','start','end','start_sample','end_sample','target_rms_dbfs']);w.writeheader();w.writerows(rows)
    dump(a.out/'report.json',dict(backend=a.backend,source_sha256=sha(src),source_frames=info.frames,sample_rate=44100,events=len(rows),events_sha256=sha(a.out/'events.json'),rtf=elapsed/(info.frames/44100),within_3rtf=elapsed<=3*info.frames/44100,**diag,**rep))
    print('Recognition complete; inspect report.json for warnings/runtime.',flush=True)
if __name__=='__main__':main()
