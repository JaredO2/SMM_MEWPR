"""Production bridge utility: correct a native FLOAT WAV, keeping the original stem clock."""
import argparse,json,math,os
from pathlib import Path
import numpy as np,soundfile as sf
from amplitude import match_gain,terminal_fade,rms
from native_helpers import headroom_info,sha,info,stereo,write

## @brief Execute the command-line entry point.
def main():
    a=argparse.ArgumentParser();a.add_argument('source',type=Path);a.add_argument('native',type=Path);a.add_argument('native_log',type=Path);a.add_argument('output',type=Path);a.add_argument('--report',required=True,type=Path);a.add_argument('--song-reference',type=Path,help='Full original aligned song, not a separated stem');a.add_argument('--confirmed-song-fade',action='store_true',help='Enable extra correction only for a known existing terminal song fade');p=a.parse_args()
    paths=[v.resolve() for v in (p.source,p.native,p.native_log,p.output,p.report)]
    if p.song_reference is not None:paths.append(p.song_reference.resolve())
    if len(set(paths))!=len(paths) or p.output.exists() or p.report.exists():raise ValueError('Refuse to overwrite inputs or outputs')
    n=info(p.source)
    if info(p.native)!=n:raise ValueError('Unaligned render')
    peak,head=headroom_info(p.native_log,True);s=stereo(sf.read(p.source,dtype='float64',always_2d=True)[0]);x=stereo(sf.read(p.native,dtype='float64',always_2d=True)[0]);observed=float(np.max(np.abs(x)))
    if not math.isclose(observed,peak*head,rel_tol=1e-6,abs_tol=1e-8):raise ValueError('Native headroom metadata mismatch')
    mix=None
    if p.song_reference is not None:
        if info(p.song_reference)!=n:raise ValueError('Original song clock mismatch')
        mix=stereo(sf.read(p.song_reference,dtype='float64',always_2d=True)[0])
    x/=head;g,db=match_gain(s,x);x*=g;y,report=terminal_fade(s,x,song_reference=mix,confirmed_fade=p.confirmed_song_fade)

    p.output.parent.mkdir(parents=True,exist_ok=True);tmp=p.output.with_suffix('.partial.wav');sf.write(tmp,y,44100,subtype='FLOAT',format='WAV');os.replace(tmp,p.output)
    if info(p.output)!=n:raise ValueError('Output frame count changed')
    p.report.parent.mkdir(parents=True,exist_ok=True);write(p.report,dict(source_sha256=sha(p.source),native_sha256=sha(p.native),song_reference_sha256=sha(p.song_reference) if p.song_reference else None,output_sha256=sha(p.output),frames=n,required_gain_db=db,native_headroom_gain=head,replacement_peak=float(np.abs(y).max()),replacement_rms=rms(y),fade=report))
if __name__=='__main__':main()
