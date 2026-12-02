"""Discover audio sources, associate supplied stems and report routing decisions."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

SUPPORTED = {'.wav', '.flac', '.mp3'}
OTHER_AUDIO = {'.aiff', '.aif', '.ogg', '.m4a', '.wma', '.aac', '.opus', '.mp4'}
SEPARATOR = re.compile(r'^(?:\s+[-–—]\s*|[_\s]+|\s*\(|\s*\[)')


## @brief Handle loose match.
# @param original Original.
# @param stem Stem.
# @return True if the condition is satisfied; otherwise false.
def loose_match(original, stem):
    prefix = original.stem
    return stem.stem[:len(prefix)].casefold() == prefix.casefold() and bool(SEPARATOR.match(stem.stem[len(prefix):]))


## @brief Handle folder match.
# @param original Original.
# @param folder Folder.
# @return True if the condition is satisfied; otherwise false.
def folder_match(original, folder):
    return folder.name.casefold() in (original.stem.casefold(), original.stem.casefold() + ' stems')


## @brief Compute the SHA-256 fingerprint of a file.
# @param path Filesystem path.
# @return Hexadecimal SHA-256 digest.
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


## @brief Handle probe.
# @param path Filesystem path.
# @param verify_decode Verify decode.
# @param hashes Hashes.
# @return Result of probe.
def probe(path, verify_decode=False, hashes=False):
    if path.suffix.lower() not in SUPPORTED:
        return {'status': 'unsupported_format'}
    try:
        size = path.stat().st_size
        if not size:
            raise ValueError('Empty file')
        cmd = ['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_streams', '-show_format', '-of', 'json', str(path)]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        data = json.loads(result.stdout)
        streams = data.get('streams', [])
        if len(streams) != 1 or streams[0].get('channels') not in (1, 2):
            raise ValueError('Expected exactly one mono or stereo audio stream')
        s = streams[0]
        seconds = float(s.get('duration') or data['format']['duration'])
        if not 0 < seconds < float('inf'):
            raise ValueError('Invalid duration')
        record = {'status': 'metadata_valid', 'size_bytes': size, 'codec': s.get('codec_name'),
                  'sample_rate': int(s['sample_rate']), 'channels': s['channels'], 'duration_seconds': seconds}
        if verify_decode:
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(path), '-map', '0:a:0', '-f', 'null', '-'], check=True, capture_output=True, text=True, timeout=600)
            record['status'] = 'decode_valid'
        if hashes:
            record['sha256'] = digest(path)
        return record
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return {'status': 'invalid_audio', 'error': str(getattr(exc, 'stderr', None) or exc).strip()}


## @brief Discover.
# @param root Project or workspace root directory.
# @param explicit_demucs Explicit demucs.
# @param verify_decode Verify decode.
# @param hashes Hashes.
# @return Mapping containing the computed records.
def discover(root, *, explicit_demucs=(), verify_decode=False, hashes=False):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Input root must be a directory')
    ## @brief Handle input directory.
    # @param name Name or identifier.
    # @return Result of input directory.
    def input_directory(name):
        matches = [p for p in root.iterdir() if p.name.casefold() == name]
        if len(matches) > 1:
            raise ValueError('Ambiguous input directory: ' + name)
        if matches and not matches[0].is_dir():
            raise ValueError('Expected directory: ' + name)
        return matches[0] if matches else root / name

    stems = input_directory('stems')
    solo = input_directory('single_instrument_song')
    ## @brief Handle audio files.
    # @param directory Directory.
    # @return Result of audio files.
    def audio_files(directory):
        return sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED | OTHER_AUDIO), key=lambda p: (p.name.casefold(), p.name))
    ## @brief Handle rel.
    # @param p Path or input value.
    # @return Result of rel.
    def rel(p):
        return p.relative_to(root).as_posix()
    originals = audio_files(root)
    solos = audio_files(solo) if solo.is_dir() else []
    loose = audio_files(stems) if stems.is_dir() else []
    folders = sorted((p for p in stems.iterdir() if p.is_dir()), key=lambda p: (p.name.casefold(), p.name)) if stems.is_dir() else []
    nested = {d: audio_files(d) for d in folders}
    all_stems = loose + [p for d in folders for p in nested[d]]
    records = {p: dict(path=rel(p), **probe(p, verify_decode, hashes)) for p in originals + solos + all_stems}
    requests = set(explicit_demucs)
    if requests - {rel(p) for p in originals}:
        raise ValueError('Unknown root Demucs request: ' + ', '.join(sorted(requests - {rel(p) for p in originals})))
    groups = defaultdict(list)
    issues = defaultdict(list)
    types = defaultdict(set)
    unresolved = set()
    orphans = []
    bases = defaultdict(list)
    for p in originals:
        bases[p.stem.casefold()].append(p)
    for owners in bases.values():
        if len(owners) > 1:
            for p in owners:
                issues[p].append('ambiguous_same_basename')
    ## @brief Handle block.
    # @param owners Owners.
    # @param files Files.
    # @param reason Reason.
    def block(owners, files, reason):
        for p in owners:
            issues[p].append(reason)
        unresolved.update(files)
    for s in loose:
        owners = [p for p in originals if loose_match(p, s)]
        if not owners:
            orphans.append(s)
            continue
        length = max(len(p.stem) for p in owners)
        winners = [p for p in owners if len(p.stem) == length]
        if len(winners) != 1:
            block(winners, [s], 'ambiguous_loose_stem:' + rel(s))
        else:
            groups[winners[0]].append(s)
            types[winners[0]].add('loose')
    for folder, files in nested.items():
        owners = [p for p in originals if folder_match(p, folder)]
        if not owners:
            orphans.extend(files)
            continue
        if len(owners) != 1:
            block(owners, files, 'ambiguous_folder:' + rel(folder))
            continue
        owner = owners[0]
        types[owner].add(rel(folder))
        if not files:
            issues[owner].append('empty_matching_folder:' + rel(folder))
        for s in files:
            other = [p for p in originals if p != owner and loose_match(p, s)]
            if other:
                block([owner] + other, [s], 'conflicting_folder_and_filename:' + rel(s))
            else:
                groups[owner].append(s)
    cases = []
    valid = {'metadata_valid', 'decode_valid'}
    for p in originals:
        ss = groups[p]
        warnings = []
        if len(types[p]) > 1:
            issues[p].append('multiple_stem_locations_review_required')
        if len({s.stem.casefold() for s in ss}) != len(ss):
            issues[p].append('duplicate_stem_basename')
        if records[p]['status'] not in valid:
            issues[p].append('invalid_or_unsupported_primary')
        for s in ss:
            if records[s]['status'] not in valid:
                issues[p].append('invalid_or_unsupported_stem:' + rel(s))
            for key in ('sample_rate', 'channels', 'duration_seconds'):
                a, b = records[p].get(key), records[s].get(key)
                if a is not None and b is not None and a != b:
                    warnings.append({'stem': rel(s), 'field': key, 'original': a, 'stem_value': b})
        route = 'blocked' if issues[p] else 'author_stems' if ss else 'demucs_required'
        if ss and rel(p) in requests:
            warnings.append({'message': 'Supplied stems take priority over Demucs request'})
        cases.append({'primary': rel(p), 'route': route, 'matched_stems': [rel(s) for s in ss],
                      'issues': sorted(set(issues[p])), 'warnings': warnings,
                      'review': 'verify_target_isolation_and_stem_set_completeness' if ss else 'verify_separated_target_isolation' if route == 'demucs_required' else 'review_route',
                      'demucs_requested': rel(p) in requests})
        records[p].update(role='root_original', route=route, owner=rel(p))
        for s in ss:
            records[s].update(role='associated_stem', route=route, owner=rel(p))
    for p in solos:
        route = 'standalone' if records[p]['status'] in valid else 'blocked'
        records[p].update(role='single_instrument_song', route=route, owner=rel(p))
        cases.append({'primary': rel(p), 'route': route, 'matched_stems': [], 'warnings': [],
                      'issues': [] if route == 'standalone' else ['invalid_or_unsupported_primary'],
                      'review': 'user_declared_single_instrument', 'demucs_requested': False})
    for s in orphans:
        route = 'standalone' if records[s]['status'] in valid else 'blocked'
        records[s].update(role='orphan_stem', route=route, owner=rel(s))
        cases.append({'primary': rel(s), 'route': route, 'matched_stems': [], 'warnings': [],
                      'issues': [] if route == 'standalone' else ['invalid_or_unsupported_primary'],
                      'review': 'confirm_orphan_isolation_and_intended_use', 'demucs_requested': False})
    for s in unresolved:
        records[s].update(role='unresolved_stem', route='blocked', owner='')
    ignored = [rel(p) for d in folders for p in d.iterdir() if p.is_dir()]
    ignored += [rel(p) for p in root.iterdir() if p.is_dir() and p not in (stems, solo)]
    if solo.is_dir():
        ignored += [rel(p) for p in solo.iterdir() if p.is_dir()]
    for case in cases:
        route = case['route']
        case['requires_demucs'] = route == 'demucs_required'
        case['requires_reintegration'] = route in ('author_stems', 'demucs_required')
        case['requires_orphan_review'] = records[root / case['primary']]['role'] == 'orphan_stem'
    return {'schema_version': 2, 'input_root': str(root), 'supported_extensions': sorted(SUPPORTED),
            'metadata_scope': 'full_decode' if verify_decode else 'header_probe_only', 'sha256_enabled': hashes,
            'counts': {'root_audio': len(originals), 'single_instrument_audio': len(solos), 'stem_audio': len(all_stems), 'cases': len(cases),
                       'routes': dict(Counter(c['route'] for c in cases)), 'file_roles': dict(Counter(r['role'] for r in records.values()))},
            'ignored_directories': sorted(ignored), 'cases': cases, 'files': list(records.values()),
            'note': 'Routes are inventory recommendations only. Root mixes without supplied stems require Demucs; declared solo works bypass separation and reintegration. Orphan stems require review before execution. Isolation, completeness, alignment and reconstruction eligibility are not established by filenames or metadata. No audio processing performed.'}


## @brief Execute the command-line entry point.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('audio_input'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--demucs', action='append', default=[], metavar='ROOT_FILENAME', help='Record a root separation request (unmatched root mixes already require Demucs)')
    parser.add_argument('--verify-decode', action='store_true')
    parser.add_argument('--sha256', action='store_true')
    args = parser.parse_args()
    if not shutil.which('ffprobe') or (args.verify_decode and not shutil.which('ffmpeg')):
        parser.error('Required FFmpeg tools not found on PATH')
    root, out = args.input_root.resolve(), args.output.resolve()
    if root == out or root in out.parents:
        parser.error('Output must be outside the audio input directory')
    if out.exists():
        parser.error('Output directory already exists')
    report = discover(root, explicit_demucs=args.demucs, verify_decode=args.verify_decode, hashes=args.sha256)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'inventory.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    columns = ['path', 'role', 'owner', 'route', 'status', 'size_bytes', 'codec', 'sample_rate', 'channels', 'duration_seconds', 'sha256', 'error']
    with (out / 'inventory.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore'); w.writeheader(); w.writerows(report['files'])
    with (out / 'compositions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(['primary', 'route', 'stem_count', 'matched_stems', 'issues', 'warnings', 'review', 'requires_demucs', 'requires_reintegration', 'requires_orphan_review'])
        for c in report['cases']:
            w.writerow([c['primary'], c['route'], len(c['matched_stems']), json.dumps(c['matched_stems'], ensure_ascii=False), json.dumps(c['issues']), json.dumps(c['warnings'], ensure_ascii=False), c['review'], c['requires_demucs'], c['requires_reintegration'], c['requires_orphan_review']])
    print(json.dumps(report['counts'], indent=2))
    print('Inventory:', out)


if __name__ == '__main__':
    main()
