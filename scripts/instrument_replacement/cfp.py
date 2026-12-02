"""CFP-inspired candidate evidence, not a reproduction of Su & Yang 2015.
No reference or recognizer activations enter feature extraction or decisions.
"""
import numpy as np
from scipy import fft
from collections import defaultdict
import math
SR=22050; HOP=441; NFFT=16384; WINDOWS=(4096,8192); CHUNK=250
MIN_MIDI=24; MAX_MIDI=96; SILENCE=1e-5
FREQ=440*2**((np.arange(128)-69)/12)

GRID=FREQ[:,None]*2**(np.linspace(-35,35,7)[None,:]/1200)
VALID=(np.arange(128)>=MIN_MIDI)&(np.arange(128)<=MAX_MIDI)
THRESHOLDS=(.05,.10,.20)
POLICIES={'control':None,'frequency_only':('frequency',.10,'all'),'periodicity_only':('periodicity',.10,'all')}
for level,th in zip(('gentle','moderate','strong'),THRESHOLDS):
 for target in ('all','harmonic'):
  POLICIES[f'cfp_{level}_{target}']=('cfp',th,target)
POLICIES['cfp_moderate_octave_protected']=('cfp',.10,'non_octave')

## @brief Handle interp peaks.
# @param x Input value or array.
# @param coords Coords.
# @return Result of interp peaks.
def interp_peaks(x,coords):
 coords=np.clip(coords,0,x.shape[1]-1);lo=np.floor(coords).astype(int);hi=np.minimum(lo+1,x.shape[1]-1);frac=coords-lo
 return ((1-frac)*x[:,lo]+frac*x[:,hi]).max(axis=-1)

## @brief Handle norm.
# @param x Input value or array.
# @return Result of norm.
def norm(x):
 x=np.maximum(x,0);x[:,~VALID]=0
 return (x/np.maximum(x.max(axis=1,keepdims=True),1e-12)).astype(np.float32)

## @brief Centers in original resampled sample clock. Padding only at source boundaries.
# @param x Input value or array.
# @param centers Centers.
# @return Tuple containing the resulting values.
def frame_features(x,centers):
 """Centers in original resampled sample clock. Padding only at source boundaries."""
 centers=np.asarray(centers,dtype=np.int64);out=np.zeros((len(centers),128,3),np.float32);active=np.zeros((len(centers),128),bool)
 for win in WINDOWS:
  m=(np.arange(128)<48) if win==8192 else (np.arange(128)>=48)
  m &= VALID
  offsets=np.arange(win)-win//2;idx=centers[:,None]+offsets;inside=(idx>=0)&(idx<len(x));frames=x[np.clip(idx,0,len(x)-1)]*inside
  rms=np.sqrt(np.mean(frames**2,axis=1));frames=frames*np.hanning(win).astype(np.float32)
  mag=np.abs(fft.rfft(frames,n=NFFT,axis=1));mag/=np.maximum(mag.max(axis=1,keepdims=True),1e-12)

  cep=fft.irfft(mag**.24,n=NFFT,axis=1)[:,:NFFT//2];cep=np.maximum(cep,0)
  spec=norm(interp_peaks(np.log1p(10*mag),GRID*NFFT/SR))
  period=norm(interp_peaks(cep,SR/GRID))
  joint=norm(spec*period)
  out[:,m,0]=spec[:,m];out[:,m,1]=period[:,m];out[:,m,2]=joint[:,m]
  active[:,m]=(rms>=SILENCE)[:,None]
 out[~active]=0
 return out,active

## @brief Handle harmonic flags.
# @param es Es.
# @return Result of harmonic flags.
def harmonic_flags(es):
 by=defaultdict(list)
 for e in es:by[e['midi']].append(e)

 results=[]
 for e in es:
  hits=set();dur=e['end']-e['start']
  for k in range(2,9):
   delta=12*math.log2(k);n=round(delta)
   if abs(delta-n)>.4:continue
   for r in by[e['midi']-n]:
    if min(e['end'],r['end'])-max(e['start'],r['start'])>=.5*dur-1e-10:
     hits.add(k);break
  results.append(sorted(hits))
 return results

## @brief Handle evidence.
# @param es Es.
# @param features Features.
# @param active Active.
# @param t T.
# @return Result of evidence.
def evidence(es,features,active,t):
 flags=harmonic_flags(es);result=[]
 for e,h in zip(es,flags):
  m=e['midi'];i,j=np.searchsorted(t,[e['start'],e['end']]);a=active[i:j,m];n=int(a.sum());row=dict(id=e['id'],midi=m,start=e['start'],end=e['end'],frames=j-i,active_frames=n,harmonics=';'.join(map(str,h)),assessable=bool(VALID[m] and n>=3 and n>=.5*(j-i)))
  for ix,k in enumerate(('frequency','periodicity','cfp')):
   v=features[i:j,m,ix][a]
   row[k+'_median']=float(np.median(v)) if n else None;row[k+'_p90']=float(np.quantile(v,.9)) if n else None
   for th in THRESHOLDS:row[f'{k}_support_{th:.2f}']=float(np.mean(v>=th)) if n else None
  result.append(row)
 return result

## @brief Handle decision.
# @param r R.
# @param policy Policy.
# @return Result of decision.
def decision(r,policy):
 if policy is None:return 'control'
 kind,th,target=policy
 if not r['assessable']:return 'unassessed_keep'
 hs=[int(x) for x in r['harmonics'].split(';') if x]
 if target=='harmonic' and not hs:return 'not_targeted_keep'
 if target=='non_octave' and not any(k not in (2,4,8) for k in hs):return 'octave_or_unrelated_keep'

 return 'exclude' if r[f'{kind}_support_{th:.2f}']<.20 else 'supported_keep'
