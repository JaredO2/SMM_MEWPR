"""Command-line interface for aligned instrument replacement."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_functions import (mix_outputs, performance_from_recognition, render_performance,
                             replace_instrument, tail_policy)


## @brief Execute the command-line entry point.
# @param argv Command-line arguments.
# @return Process exit status.
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--zones', type=Path, required=True); p.add_argument('--renderer', type=Path, required=True)
    p.add_argument('--instrument-id', required=True); p.add_argument('--preset-id', default='default')
    p.add_argument('--family', required=True, choices=('piano', 'marimba', 'vibraphone', 'nylon_guitar', 'steel_guitar', 'handpan', 'steelpan', 'other'))
    p.add_argument('--backend', choices=('muscriptor', 'basicpitch-cfp'), default='muscriptor')
    p.add_argument('--bp-exe', type=Path); p.add_argument('--bp-model', type=Path)
    p.add_argument('--tail-mode', choices=('auto', 'legacy', 'natural_decay', 'damper_proxy', 'minimum_ring'), default='auto')
    p.add_argument('--minimum-ms', type=int); p.add_argument('--asset-provenance', type=Path)
    p.add_argument('--song-reference', type=Path); p.add_argument('--confirmed-song-fade', action='store_true')
    p.add_argument('--accompaniment', type=Path, action='append', default=[])
    a = p.parse_args(argv)
    if a.confirmed_song_fade and not a.song_reference:
        p.error('--confirmed-song-fade requires --song-reference')
    if a.backend == 'basicpitch-cfp' and (not a.bp_exe or not a.bp_model):
        p.error('Basic Pitch + CFP requires --bp-exe and --bp-model')
    return replace_instrument(**vars(a))


if __name__ == '__main__':
    main()
