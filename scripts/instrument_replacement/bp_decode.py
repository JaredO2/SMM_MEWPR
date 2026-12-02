import math,csv,time
import numpy as np
## @brief Handle frame time.
# @param i Index.
# @return Result of frame time.
def frame_time(i):return ((i//142)*36164+(i%142)*256)/22050.

## @brief Handle canonical.
# @param events Note event sequence.
# @return Result of canonical.
def canonical(events):return sorted(events,key=lambda e:(e['start'],e['midi'],e['end']))

## @brief Mirror the audited hysteresis decoder; no waveform/timeline alteration.
# @param notes Notes.
# @param onsets Onsets.
# @param duration Duration of the relevant input or event.
# @param profile Profile.
# @param progress Progress.
# @return Result of decode.
def decode(notes,onsets,duration,profile,progress=False):
 """Mirror the audited hysteresis decoder; no waveform/timeline alteration."""
 ft,ot,ct,gap,ms=profile;ft,ot,ct=map(np.float32,(ft,ot,ct));minimum=max(1,math.ceil(ms/1000/(256/22050)))
 result=[];N=notes.shape[0]
 for p in range(88):
  n=np.clip(notes[:,p],0,1);o=np.clip(onsets[:,p],0,1)
  above=n>=ft;hold=n>=ct;peak=(o>=ot)&np.r_[True,o[1:]>=o[:-1]]&np.r_[o[:-1]>o[1:],True];attack=peak&hold
  active=False;start=last=low=0
  ## @brief Handle emit.
  # @param finish Finish.
  def emit(finish):
   finish=min(finish,N)
   if finish-start<minimum:return
   s=frame_time(start);e=min(frame_time(finish),duration)
   if e<=s:return

   op=float(np.max(o[max(0,start-3):min(N,start+4)]))
   result.append(dict(midi=p+21,start=s,end=e,mean=float(np.float32(np.mean(n[start:finish],dtype=np.float64))),onset_peak=op,first_frame=start,end_frame=finish))
  for t,(a,h,k) in enumerate(zip(above,hold,attack)):
   if not active:
    if a or k:active=True;start=last=t;low=0
    continue
   if k and t-start>=max(minimum,5):
    emit(min(t,last+1));start=last=t;low=0
   if h:last=t;low=0
   else:
    low+=1
    if low>gap:emit(last+1);active=False;low=0
  if active:emit(last+1)
  if progress and (p+1)%22==0:print(f'    decode pitches {p+1}/88',flush=True)
 return canonical(result)

## @brief Load evidence.
# @param path Filesystem path.
# @param duration Duration of the relevant input or event.
# @return Tuple containing the resulting values.
def load_evidence(path,duration):

 chunks=[];count=0;start=time.monotonic()
 with path.open('r',encoding='utf-8-sig',newline='') as f:
  if f.readline().strip()!='time_s,midi,note_activation,onset_activation':raise RuntimeError('Unexpected evidence header')
  while True:

   import itertools
   lines=list(itertools.islice(f,88000))
   if not lines:break
   a=np.loadtxt(lines,delimiter=',',dtype=np.float64,ndmin=2)
   if a.shape[1]!=4 or len(a)%88 or not np.isfinite(a).all():raise RuntimeError('Malformed evidence')
   a=a.reshape(-1,88,4);indices=np.arange(count,count+len(a));times=((indices//142)*36164+(indices%142)*256)/22050.
   if not np.all(a[:,:,1]==np.arange(21,109)) or not np.allclose(a[:,:,0],times[:,None],atol=1e-6,rtol=0):raise RuntimeError('Evidence timing/pitch grid mismatch')
   if (a[:,:,2:]< -1e-6).any() or (a[:,:,2:]>1.000001).any():raise RuntimeError('Invalid neural activations')
   chunks.append(a[:,:,2:].astype(np.float32));count+=len(a)
   if count%10000==0:print(f'    Parsed {count} neural frames | elapsed {time.monotonic()-start:.0f}s',flush=True)
 if not count or frame_time(count-1)>=duration or frame_time(count)<duration-1e-6:raise RuntimeError('Evidence coverage does not match source duration')
 a=np.concatenate(chunks,axis=0);return a[:,:,0],a[:,:,1]
