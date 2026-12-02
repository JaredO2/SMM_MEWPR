"""Native render metadata and audio I/O."""
import hashlib, json, math, os
import numpy as np
import soundfile as sf
RATE=44100

## @brief Handle headroom info.
# @param log Log destination.
# @param required Required.
# @return Tuple containing the resulting values.
def headroom_info(log,required):
 rows=[line.split('\t') for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('HEADROOM\t')]
 if not rows and not required:return None,1.0
 if len(rows)!=1 or len(rows[0])!=3:raise ValueError('Missing/invalid native headroom metadata')
 peak,gain=map(float,rows[0][1:]);expected=0.966/peak if peak>1 else 1.
 if not math.isfinite(peak) or peak<0 or not math.isfinite(gain) or not 0<gain<=1 or not math.isclose(gain,expected,rel_tol=1e-12):raise ValueError('Invalid native headroom metadata')
 return peak,gain

## @brief Compute the SHA-256 fingerprint of a file.
# @param p Path or input value.
# @return Hexadecimal SHA-256 digest.
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

## @brief Write.
# @param p Path or input value.
# @param d D.
def write(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8');os.replace(t,p)

## @brief Handle info.
# @param p Path or input value.
# @return Result of info.
def info(p):
 s=sf.info(str(p))
 if s.samplerate!=RATE or s.channels not in (1,2):raise ValueError('Expected 44.1kHz mono/stereo: '+str(p))
 return s.frames

## @brief Handle stereo.
# @param x Input value or array.
# @return Result of stereo.
def stereo(x):return x if x.shape[1]==2 else np.repeat(x,2,axis=1)
