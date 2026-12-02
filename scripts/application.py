"""Application entry point for audio preparation, emotion evaluation and stem routing."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from music_functions import sha

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config' / 'application.json'
CLASSIFIERS = ('essentia_deam', 'essentia_emomusic_vggish')
MODEL_FILES = ('msd-musicnn-1.pb', 'deam-msd-musicnn-2.pb',
               'audioset-vggish-3.pb', 'emomusic-audioset-vggish-2.pb')


## @brief Write a JSON document to the specified destination.
# @param path Filesystem path.
# @param value Value to process.
def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


## @brief Load application settings from a JSON configuration file.
# @param path Filesystem path.
# @return Parsed application settings.
def load_settings(path=CONFIG):
    settings = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return validate_settings(settings)


## @brief Validate the audio and emotion-analysis configuration.
# @param settings Settings for the operation.
# @return Result of validate settings.
def validate_settings(settings):
    audio, mer = settings['audio'], settings['emotion']
    if settings['schema_version'] != 1 or audio['sample_rate'] != 44100:
        raise ValueError('Unsupported application schema or audio clock')
    if tuple(mer['classifiers']) != CLASSIFIERS or mer['ensemble'] != 'none':
        raise ValueError('Application requires both independent classifiers without an ensemble')
    if mer['threads'] != 1 or type(mer['threads']) is not int:
        raise ValueError('MER requires one library thread')
    for value, minimum in ((audio['decode_timeout_seconds'], 1), (mer['timeout_seconds'], 5),
                           (mer['memory_mb'], 512)):
        if type(value) is not int or value < minimum:
            raise ValueError('Invalid resource limits')
    return settings


## @brief Resolve a configured installation path relative to the project root.
# @param value Value to process.
# @return Absolute path to the configured resource.
def installed_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).absolute()


## @brief Check the required runtime platform and external audio tools.
def require_tools():
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Run this application in WSL or Linux for guarded MER execution')
    if not Path('/proc/self/statm').is_file():
        raise RuntimeError('Linux process memory monitoring is unavailable')
    for tool in ('ffmpeg', 'ffprobe'):
        if shutil.which(tool) is None:
            raise RuntimeError(f'{tool} is missing; install ffmpeg in WSL')
    import numpy
    import soundfile


## @brief Decode one mono or stereo stream to lossless 44.1 kHz float PCM.
# @param source Source input.
# @param destination Destination path or object.
# @param timeout Maximum execution time.
# @return Mapping containing the computed records.
def prepare_audio(source, destination, *, timeout=600):
    """Decode one mono or stereo stream to lossless 44.1 kHz float PCM."""
    import numpy as np
    import soundfile as sf

    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    if not source.is_file() or destination.exists():
        raise ValueError('Expected an existing input file and a new output file')
    fingerprint = sha(source)
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a',
                            '-show_streams', '-of', 'json', str(source)],
                           check=True, capture_output=True, text=True, timeout=timeout)
    streams = json.loads(probe.stdout)['streams']
    if len(streams) != 1 or streams[0].get('channels') not in (1, 2):
        raise ValueError('Input must contain exactly one mono or stereo audio stream')
    stream = streams[0]
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-n', '-i', str(source),
               '-map', '0:a:0', '-vn', '-ar', '44100', '-c:a', 'pcm_f32le', str(destination)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=timeout)
        info = sf.info(destination)
        if (info.samplerate, info.channels, info.subtype) != (44100, stream['channels'], 'FLOAT') or info.frames < 1:
            raise ValueError('Prepared audio does not match the required format')
        peak, energy, count = 0., 0., 0
        with sf.SoundFile(destination) as f:
            for block in f.blocks(blocksize=65536, dtype='float64', always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError('Nonfinite audio samples')
                peak = max(peak, float(np.max(np.abs(block))))
                energy += float(np.sum(block * block))
                count += block.size
        if not count or energy <= 0 or not math.isfinite(energy):
            raise ValueError('Empty, silent or invalid audio')
        if sha(source) != fingerprint:
            raise ValueError('Input changed during audio preparation')
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return {'source': str(source), 'source_sha256': fingerprint, 'source_codec': stream.get('codec_name'),
            'source_sample_rate': int(stream['sample_rate']), 'channels': info.channels,
            'prepared_file': destination.name, 'prepared_sha256': sha(destination),
            'sample_rate': info.samplerate, 'frames': info.frames,
            'duration_seconds': info.frames / info.samplerate, 'peak': peak,
            'rms_dbfs': 10 * math.log10(energy / count), 'applied_gain_db': 0.0,
            'decode_command': command}


## @brief Validate the required classifier model files and optionally download missing models.
# @param models Directory or collection of classifier models.
# @param download Whether downloading missing model files is allowed.
def validate_models(models, *, download=False):
    if not download:
        missing = [name for name in MODEL_FILES if not (models / name).is_file()
                   or (models / name).stat().st_size < 2048]
        if missing:
            raise FileNotFoundError('Missing or incomplete MER models: ' + ', '.join(missing)
                                    + '; install them or explicitly allow --download-models')


## @brief Execute an emotion-analysis subprocess under the configured resource limits.
# @param command Subprocess command and arguments.
# @param log Log destination.
# @param settings Settings for the operation.
def guarded_mer(command, log, settings):
    from workflow_functions import component
    guard = component('guarded_emotion')
    code = guard.run_limited_command(command, log, timeout_seconds=settings['timeout_seconds'],
                                     memory_mb=settings['memory_mb'], threads=settings['threads'])
    if code:
        raise RuntimeError(f'MER process exited {code}; see {log}')


## @brief Read and validate original-composition classifier scores.
# @param output Output destination or result container.
# @param fingerprint Expected content fingerprint.
# @return Classifier-specific original emotion scores.
def read_original_scores(output, fingerprint):
    progress = json.loads((output / 'progress.json').read_text(encoding='utf-8'))
    if progress['stage'] != 'complete':
        raise ValueError('Emotion evaluation did not finish')
    metadata = json.loads((output / 'metadata.json').read_text(encoding='utf-8'))
    if (set(metadata['classifier_models']) != set(CLASSIFIERS)
            or metadata['candidates'] or metadata['reference_label'] != 'Original'
            or metadata['ensemble_method'] != 'none' or metadata['level_matching']):
        raise ValueError('Unexpected original evaluation settings')
    with (output / 'summary.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(CLASSIFIERS) or {row['classifier_id'] for row in rows} != set(CLASSIFIERS):
        raise ValueError('Incomplete or duplicate classifier results')
    scores = {}
    for row in rows:
        if row['sha256'] != fingerprint or row['condition'] != 'original' or row['instrument'] != 'Original':
            raise ValueError('Original score provenance mismatch')
        v, a = float(row['valence_unit']), float(row['arousal_unit'])
        if not all(math.isfinite(x) for x in (v, a)) or int(row['windows']) < 1:
            raise ValueError('Invalid classifier results')
        if any(float(row[key]) != 0 for key in ('delta_valence_unit', 'delta_arousal_unit')):
            raise ValueError('Unexpected reference delta')
        scores[row['classifier_id']] = {'valence': v, 'arousal': a, 'windows': int(row['windows']),
                                        'outside_declared_range': abs(v) > 1 or abs(a) > 1}
    return scores


## @brief Prepare the original composition and evaluate both emotion classifiers before separation.
# @param source Source input.
# @param output Output destination or result container.
# @param settings Settings for the operation.
# @param mer_python Python interpreter for the emotion-analysis environment.
# @param models Directory or collection of classifier models.
# @param download_models Whether downloading missing pretrained model files is allowed.
# @return Analysis record containing source identity and classifier results.
def analyze_original(source, output, *, settings=None, mer_python=None, models=None, download_models=False):
    """Prepare the original mix and evaluate both classifiers before separation."""
    settings = load_settings() if settings is None else validate_settings(settings)
    require_tools()
    mer = settings['emotion']
    interpreter = installed_path(mer_python or mer['python'])
    models = installed_path(models or mer['models'])
    if not interpreter.is_file():
        raise FileNotFoundError(f'MER Python not found: {interpreter}')
    validate_models(models, download=download_models)
    source = Path(source).resolve(strict=True)
    if not source.is_file():
        raise ValueError('Input must be a file')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'music.original-analysis/1', 'status': 'running', 'input': str(source),
              'settings': settings, 'mer_python': str(interpreter), 'model_directory': str(models),
              'download_models': download_models, 'stage': 'preparation'}
    report_path = output / 'analysis.json'
    stage = 'preparation'
    write_json(report_path, report)
    try:
        print('Preparing original audio...', flush=True)
        prepared = output / 'original_mix.wav'
        report['audio'] = prepare_audio(source, prepared, timeout=settings['audio']['decode_timeout_seconds'])
        stage = 'original_emotion'
        report['stage'] = stage
        write_json(report_path, report)
        print('Evaluating original emotion with both classifiers...', flush=True)
        command = [str(interpreter), '-u', str(ROOT / 'scripts' / 'mer_compare.py'),
                   '--reference', str(prepared), '--reference-only', '--output', str(output / 'emotion'),
                   '--models', str(models), '--ensemble', 'none']
        for identifier in CLASSIFIERS:
            command += ['--classifier', identifier]
        if download_models:
            command += ['--download-models']
        guarded_mer(command, output / 'mer.log', mer)
        if sha(prepared) != report['audio']['prepared_sha256'] or sha(source) != report['audio']['source_sha256']:
            raise ValueError('Audio changed during evaluation')
        report['scores'] = read_original_scores(output / 'emotion', report['audio']['prepared_sha256'])
        report.update(status='complete', stage='complete')
        write_json(report_path, report)
        return report
    except BaseException as exc:
        report.update(status='failed', failed_stage=stage, error=f'{type(exc).__name__}: {exc}')
        write_json(report_path, report)
        raise


## @brief Check dependencies and model files without running inference.
# @param settings Settings for the operation.
# @param mer_python Python interpreter for the emotion-analysis environment.
# @param models Directory or collection of classifier models.
# @return Dependency and model availability report.
def doctor(settings, *, mer_python=None, models=None):
    """Check dependencies and model files without running inference."""
    validate_settings(settings)
    require_tools()
    mer = settings['emotion']
    interpreter = installed_path(mer_python or mer['python'])
    models = installed_path(models or mer['models'])
    if not interpreter.is_file():
        raise FileNotFoundError(f'MER Python not found: {interpreter}')
    validate_models(models)
    with tempfile.TemporaryDirectory() as temp:
        log = Path(temp) / 'preflight.log'
        try:
            guarded_mer([str(interpreter), '-c',
                         'import numpy, soundfile, essentia.standard; print("MER imports OK")'], log, mer)
        except Exception:
            if log.exists():
                print(log.read_text(encoding='utf-8', errors='replace'), file=sys.stderr)
            raise
    return {'status': 'ready_for_inference_test', 'mer_python': str(interpreter),
            'ffmpeg': shutil.which('ffmpeg'), 'ffprobe': shutil.which('ffprobe'),
            'models': {name: sha(models / name) for name in MODEL_FILES}}


## @brief Execute the command-line entry point.
# @param argv Command-line arguments.
# @return Process exit status.
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'visualize':
        from circumplex import main as visualize_main
        return visualize_main(argv[1:])
    if argv and argv[0] == 'swap':
        from swap_workflow import main as swap_main
        return swap_main(argv[1:])
    if argv and argv[0] in ('instruments', 'screen', 'stage-bank', 'recognize', 'render-native'):
        from instrument_registry import main as registry_main
        command = {'instruments': 'inventory', 'stage-bank': 'stage', 'render-native': 'render'}.get(argv[0], argv[0])
        return registry_main([command] + argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, epilog='Instrument commands: instruments, screen, stage-bank, recognize, render-native, swap, visualize (use COMMAND --help).')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('doctor', 'analyze', 'prepare', 'select', 'reintegrate'):
        p = commands.add_parser(name)
        p.add_argument('--config', type=Path, default=CONFIG)
        p.add_argument('--mer-python', type=Path)
        p.add_argument('--models', type=Path)
        if name == 'prepare':
            p.add_argument('primary', help='Exact path relative to the input root')
            p.add_argument('output', type=Path)
            p.add_argument('--input-root', type=Path, default=Path('audio_input'))
            p.add_argument('--demucs-python', type=Path)
            p.add_argument('--demucs-device', choices=('cpu', 'cuda'), default='cpu')
            p.add_argument('--demucs-shifts', type=int, default=0)
            p.add_argument('--demucs-timeout', type=int, default=3600)
            p.add_argument('--download-models', action='store_true')
        elif name == 'select':
            p.add_argument('route', type=Path)
            p.add_argument('source_id')
            p.add_argument('output', type=Path)
            p.add_argument('--confirm-isolated', action='store_true')
            p.add_argument('--confirm-stem-set', action='store_true')
        elif name == 'reintegrate':
            p.add_argument('selection', type=Path)
            p.add_argument('replacement', type=Path)
            p.add_argument('output', type=Path)
        elif name == 'analyze':
            p.add_argument('source', type=Path)
            p.add_argument('output', type=Path)
            p.add_argument('--download-models', action='store_true')
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config)
        if args.command == 'doctor':
            result = doctor(settings, mer_python=args.mer_python, models=args.models)
        elif args.command == 'prepare':
            from stem_workflow import prepare
            if args.demucs_timeout < 1 or args.demucs_shifts < 0:
                raise ValueError('Invalid Demucs resource settings')
            ## @brief Analyze.
            # @param source Source input.
            # @param output Output destination or result container.
            # @return Result of analyze.
            def analyze(source, output):
                return analyze_original(source, output, settings=settings, mer_python=args.mer_python,
                                        models=args.models, download_models=args.download_models)
            result = prepare(args.primary, args.output, input_root=args.input_root, settings=settings,
                             analyze=analyze, write_json=write_json,
                             demucs_python=installed_path(args.demucs_python or '~/.venvs/polyphony-demucs/bin/python'),
                             demucs_device=args.demucs_device, demucs_shifts=args.demucs_shifts,
                             demucs_timeout=args.demucs_timeout)
        elif args.command == 'select':
            from stem_workflow import select
            result = select(args.route, args.source_id, args.output, confirmed_isolated=args.confirm_isolated,
                            confirmed_stem_set=args.confirm_stem_set, prepare_audio=prepare_audio,
                            write_json=write_json, timeout=settings['audio']['decode_timeout_seconds'])
        elif args.command == 'reintegrate':
            from stem_workflow import reintegrate
            result = reintegrate(args.selection, args.replacement, args.output, write_json=write_json,
                                 timeout=settings['audio']['decode_timeout_seconds'])
        else:
            result = analyze_original(args.source, args.output, settings=settings,
                                      mer_python=args.mer_python, models=args.models,
                                      download_models=args.download_models)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
