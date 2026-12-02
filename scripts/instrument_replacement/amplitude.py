"""Source-guided note energy and conservative terminal-fade attenuation.
No reference MIDI, timing edits, inserted attacks, or per-variant boost in fade guard.
"""
import math
import numpy as np
import soundfile as sf
RATE=44100

## @brief Handle guided events.
# @param source Source input.
# @param events Note event sequence.
# @return Result of guided events.
def guided_events(source, events):
    info=sf.info(str(source)); n=info.frames
    if info.samplerate!=RATE or info.channels not in (1,2) or n<=0: raise ValueError('Expected nonempty 44.1 kHz mono/stereo stem')

    es=[dict(e) for e in events]; delta=np.zeros(n+1,np.int32)
    for e in es:
        a,b=e['start_sample'],e['end_sample']
        if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<b<=n: raise ValueError('Invalid event clock')
        delta[a]+=1;delta[b]-=1
    np.cumsum(delta,out=delta)
    edges=np.array(sorted({0,n}|{e[k] for e in es for k in ('start_sample','end_sample')}),dtype=np.int64)
    prefix=np.zeros(len(edges)); total=0.; pos=0
    with sf.SoundFile(str(source)) as f:
        for a in range(0,n,262144):
            x=f.read(min(262144,n-a),dtype='float64',always_2d=True)
            if len(x)!=min(262144,n-a) or not np.isfinite(x).all(): raise ValueError('Bad source PCM')
            q=np.r_[0.,np.cumsum(np.mean(x*x,axis=1)/np.maximum(1,delta[a:a+len(x)]))]
            j=np.searchsorted(edges,a+len(x),side='right'); prefix[pos:j]=total+q[edges[pos:j]-a];pos=j;total+=q[-1]
    for e in es:
        i,j=np.searchsorted(edges,[e['start_sample'],e['end_sample']]); power=max(0.,(prefix[j]-prefix[i])/(e['end_sample']-e['start_sample']))
        e['target_rms_dbfs']=float(np.clip(10*math.log10(max(power,1e-24)),-60,-12))
    return es

## @brief Compute root-mean-square amplitude.
# @param x Input value or array.
# @return Computed floating-point value.
def rms(x): return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))

## @brief Match gain.
# @param source Source input.
# @param unattenuated_render Unattenuated render.
# @return Tuple containing the resulting values.
def match_gain(source, unattenuated_render):
    a,b=rms(source),rms(unattenuated_render)
    if min(a,b)<=1e-12 or not math.isfinite(a+b): raise ValueError('Silent/nonfinite source or render')
    db=20*math.log10(a/b)
    if db>24: raise ValueError(f'Unattenuated RMS match requires {db:.2f} dB; +24 dB guard')
    return 10**(db/20),db

## @brief Handle block rms.
# @param x Input value or array.
# @param hop Hop.
# @return Result of block rms.
def block_rms(x,hop):
    return np.sqrt(np.array([np.mean(x[i:i+hop]**2,dtype=np.float64) for i in range(0,len(x),hop)]))

## @brief Conservative envelope diagnostic; cannot establish artistic intent. Use only full-timeline audio. Require a multi-second non-silent decline, not simply a quiet suffix or abrupt stop. Return a candidate region or None.
# @param x Input value or array.
# @param rate Sample rate or rate parameter.
# @return Mapping containing the computed records.
def progressive_terminal_decline(x,rate):
    """Conservative envelope diagnostic; cannot establish artistic intent.
    Use only full-timeline audio. Require a multi-second non-silent decline,
    not simply a quiet suffix or abrupt stop. Return a candidate region or None.
    """
    hop=round(rate*.5); a=block_rms(x,hop); active=float(np.quantile(a,.9))
    if active<=1e-12 or len(a)<10:return None
    d=20*np.log10(np.maximum(a/active,1e-12))

    live=np.flatnonzero(d>-55)
    if not len(live):return None
    end=int(live[-1]);
    if len(a)-1-end>12 or d[end]>-18:return None

    for start in range(max(0,end-59),end-7):
        v=d[start:end+1];drop=float(v[0]-v[-1]);diff=np.diff(v)
        if v[0]<-9 or drop<18 or np.min(v)<-55:continue
        if np.max(np.abs(diff))>max(7.,.4*drop):continue
        if np.mean(diff<=1.5)<.8:continue
        t=np.arange(len(v));fit=np.polyval(np.polyfit(t,v,1),t)
        r2=1-float(np.sum((v-fit)**2))/max(float(np.sum((v-v.mean())**2)),1e-12)
        if r2<.78:continue
        q=np.array([np.median(part) for part in np.array_split(v,4)])
        if np.any(np.diff(q)>-1.5):continue
        return dict(start_s=start*hop/rate,end_s=min(len(x),(end+1)*hop)/rate,drop_db=drop,trend_r2=r2)
    return None


## @brief Optional attenuation of an existing terminal song fade only. Fail closed unless a fade is confirmed and both original song and target stem show a progressive decline. No quiet-suffix-only or silence trigger.
# @param source Source input.
# @param replacement Replacement.
# @param rate Sample rate or rate parameter.
# @param song_reference Song reference.
# @param confirmed_fade Confirmed fade.
# @param detection_frames Detection frames.
# @return Tuple containing the resulting values.
def terminal_fade(source, replacement, rate=RATE, *, song_reference=None, confirmed_fade=False, detection_frames=None):
    """Optional attenuation of an existing terminal song fade only.
    Fail closed unless a fade is confirmed and both original song and target
    stem show a progressive decline. No quiet-suffix-only or silence trigger.
    """
    s=np.asarray(source,dtype=np.float64);y=np.asarray(replacement,dtype=np.float64)
    if s.shape!=y.shape or s.ndim!=2 or not len(s) or not np.isfinite(s).all() or not np.isfinite(y).all():raise ValueError('Unaligned or invalid PCM')
    mix=None if song_reference is None else np.asarray(song_reference,dtype=np.float64)
    if mix is not None and (mix.ndim!=2 or len(mix)!=len(s) or not np.isfinite(mix).all()):raise ValueError('Unaligned or invalid original song PCM')
    n=len(s) if detection_frames is None else detection_frames
    if type(n) is not int or not 0<n<=len(s):raise ValueError('Invalid fade detection clock')
    stem=progressive_terminal_decline(s[:n],rate)
    song=progressive_terminal_decline(mix[:n],rate) if mix is not None else None
    start=None;reason='no_confirmed_song_fade'
    if confirmed_fade:
        if mix is None:reason='missing_original_song'
        elif song is None:reason='no_progressive_song_decline'
        elif stem is None:reason='no_progressive_stem_decline'
        else:
            a=max(stem['start_s'],song['start_s']);b=min(stem['end_s'],song['end_s'])
            if b-a<3:reason='insufficient_common_fade_region'
            else:start=min(len(s)-1,round(a*rate));reason='confirmed_progressive_song_and_stem_fade'
    out=y.copy();minimum_gain=1.
    if start is not None:
        hop=round(rate*.1);a=block_rms(s[start:],hop);b=block_rms(y[start:],hop)
        ## @brief Handle smooth.
        # @param v V.
        # @return Result of smooth.
        def smooth(v):return np.sqrt(np.convolve(np.pad(v*v,(1,2),mode='edge'),np.ones(4)/4,mode='valid'))
        a,b=smooth(a),smooth(b);g=np.minimum(1.,a*10**(3/20)/np.maximum(b,1e-12))

        centers=np.minimum(np.arange(len(g))*hop+hop/2,len(y)-start-1)
        t=np.arange(len(y)-start);gain=np.interp(t,centers,g)
        gain=1-(1-gain)*np.minimum(1.,t/max(1,round(.5*rate)))
        out[start:]*=gain[:,None];minimum_gain=float(gain.min())
    return out,dict(enabled=start is not None,reason=reason,confirmed_fade=bool(confirmed_fade),song_decline=song,stem_decline=stem,fade_start_s=start/rate if start is not None else None,minimum_gain=minimum_gain,source_rms=rms(s),before_rms=rms(y),after_rms=rms(out),source_final_1s_rms=rms(s[-rate:]),before_final_1s_rms=rms(y[-rate:]),after_final_1s_rms=rms(out[-rate:]))
