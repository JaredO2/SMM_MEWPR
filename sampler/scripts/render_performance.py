"""Compatibility entry point for the native sampler bridge."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from music_functions import native_path, render_performance as run, sha, validate


## @brief Execute the command-line entry point.
def main():
 ap=argparse.ArgumentParser(description='Render a music.performance/1 file with a user-supplied WAV sample bank')
 ap.add_argument('--performance',type=Path,required=True);ap.add_argument('--zones',type=Path,required=True)
 ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--instrument-id',required=True);ap.add_argument('--preset-id',default='default')
 ap.add_argument('--asset-provenance',type=Path,help='Optional independently authored sample licensing and provenance metadata')
 ap.add_argument('--tail-mode',choices=('legacy','natural_decay','minimum_ring','damper_proxy'),default='legacy')
 ap.add_argument('--minimum-ms',type=int,default=0);ap.add_argument('--require-headroom',action='store_true');ap.add_argument('--native-log',type=Path)
 args=ap.parse_args();print(json.dumps(run(args.performance,args.zones,args.exe,args.out,args.instrument_id,args.preset_id,args.asset_provenance,tail_mode=args.tail_mode,minimum_ms=args.minimum_ms,require_headroom=args.require_headroom,native_log=args.native_log),indent=2))
if __name__=='__main__':main()
