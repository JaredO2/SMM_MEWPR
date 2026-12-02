"""A5: read-only, fingerprint-verified delivery of completed swap results."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import circumplex as cv

TAGS = {'essentia_deam': 'DEAM', 'essentia_emomusic_vggish': 'EmoMusic'}
REPORT_SUFFIXES = {'.json', '.csv', '.tsv', '.log', '.txt'}


## @brief Compute the SHA-256 fingerprint of a file.
# @param path Filesystem path.
# @return Hexadecimal SHA-256 digest.
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


## @brief Require.
# @param ok Ok.
# @param message Message.
def require(ok, message):
    if not ok:
        raise ValueError(message)


## @brief Handle score tag.
# @param rows Rows to process.
# @param endpoint Endpoint.
# @return Result of score tag.
def score_tag(rows, endpoint):
    return '__'.join(f"{tag}_V{rows[k][endpoint+'_valence']:+.5f}_A{rows[k][endpoint+'_arousal']:+.5f}" for k, tag in TAGS.items())


## @brief Handle confined.
# @param folder Folder.
# @param rel Rel.
# @return Result of confined.
def confined(folder, rel):
    relative = Path(rel)
    require(not relative.is_absolute() and '..' not in relative.parts and '\\' not in str(rel), 'Invalid relative artifact path: ' + str(rel))
    p = (folder / relative).resolve(strict=True)
    require(folder.resolve() in p.parents and p.is_file(), 'Artifact outside attempt: ' + str(rel))
    return p


## @brief Export.
# @param output Output destination or result container.
# @param original Original.
# @param sources Sources.
# @param diagnostics Diagnostics.
# @return Mapping containing the computed records.
def export(output, original, sources, diagnostics=False):
    items, excluded, provenance, reference, models = cv.load_sources(sources)
    original = Path(original).resolve(strict=True)
    require(original.is_file() and original.suffix.lower() in ('.wav','.flac','.mp3'), 'Expected original WAV, FLAC or MP3')
    require(sha(original) == reference[0], 'Original composition fingerprint mismatch')
    output = Path(output).resolve()
    require(not output.exists(), 'Output already exists: ' + str(output))
    for source in provenance:
        run = Path(source['run'])
        require(run != output and run not in output.parents, 'Output must be outside source run')
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='.export_', dir=output.parent) as tmp:
        stage = Path(tmp) / 'delivery'; stage.mkdir()
        files = []
        ## @brief Copy.
        # @param src Source input.
        # @param rel Rel.
        # @param expected Expected.
        # @param role Role.
        # @param instrument Instrument identifier or description.
        # @return Result of copy.
        def copy(src, rel, expected, role, instrument=None):
            require(re.fullmatch('[0-9a-f]{64}',expected or '') is not None, 'Missing fingerprint: ' + str(src))
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            require(not dst.exists(), 'Duplicate export path: ' + str(rel))
            shutil.copyfile(src, dst)
            require(sha(dst) == expected, 'Artifact fingerprint mismatch: ' + str(src))
            files.append(dict(file=dst.relative_to(stage).as_posix(),sha256=expected,bytes=dst.stat().st_size,role=role,instrument=instrument))
            return dst.relative_to(stage).as_posix()
        original_name = 'original__' + score_tag(items[0]['full'],'original') + original.suffix.lower()
        copy(original,Path('audio')/original_name,reference[0],'original_mix')
        records=[]; rows=[]
        for item in items:
            ident=item['instrument']; folder=Path(item['run'])/ident/item['attempt']
            result_path=folder/'result.json'; result=cv.read(result_path)
            require(sha(result_path)==item['result_sha256'], 'Result changed: '+ident)
            artifacts=result['artifacts']
            ## @brief Handle artifact.
            # @param rel Rel.
            # @param dest Dest.
            # @param role Role.
            # @return Result of artifact.
            def artifact(rel,dest,role):
                return copy(confined(folder,rel),dest,artifacts[rel],role,ident)
            mix_report_path=confined(folder,'mix/reintegration.json')
            require(sha(mix_report_path)==artifacts['mix/reintegration.json'],'Reintegration report fingerprint mismatch')
            mix=cv.read(mix_report_path)
            require(mix['status']=='complete' and mix['transformed']==result['mix'] and mix['reintegration_bypassed']==result['reintegration_bypassed'],'Reintegration metadata mismatch')
            solo=mix['reintegration_bypassed']
            mix_rel='replacement.wav' if solo else 'mix/transformed_mix.wav'
            stem_rel='replacement.wav' if solo else 'mix/replacement_native.wav'
            require(artifacts[mix_rel]==mix['transformed']['sha256'],'Transformed audio identity mismatch')
            require(solo or artifacts[stem_rel]==mix['replacement_native']['sha256'],'Replacement identity mismatch')
            tag=score_tag(item['full'],'transformed')
            audio_dir=Path('audio')/ident
            mix_name=artifact(mix_rel,audio_dir/('transformed_mix__'+tag+'.wav'),'transformed_mix')
            stem_name=mix_name if solo else artifact(stem_rel,audio_dir/'replacement_stem.wav','replacement_stem')
            records.append(dict(instrument=ident,original_mix='audio/'+original_name,transformed_mix=mix_name,replacement_stem=stem_name,solo=solo,mix_above_full_scale=result['mix_above_full_scale'],result_sha256=item['result_sha256'],original_duration_seconds=item['original_duration_seconds'],transformed_duration_seconds=item['transformed_duration_seconds'],tail_modes=item['tail_modes'],release_overrides_ms=item['release_overrides_ms']))
            for mode in cv.MODES:
                for k,row in item[mode].items():
                    rows.append(dict(instrument=ident,evaluation=mode,composition_sha256=reference[0],source_id=reference[1],**row))
            if diagnostics:
                base=Path('diagnostics')/ident
                copy(result_path,base/'result.json',item['result_sha256'],'result_manifest',ident)
                for rel in sorted(artifacts):
                    if Path(rel).suffix.lower() in REPORT_SUFFIXES:
                        artifact(rel,base/rel,'diagnostic',)
                for name in ('run.json','summary.json','compatibility.json'):
                    p=Path(item['run'])/name
                    source=next(s for s in provenance if s['run']==item['run'] and ident in s['selected'])
                    copy(p,base/'run'/name,source[name.split('.')[0]+'_sha256'],'run_manifest',ident)

        plots=cv.export(stage/'visualizations',sources)
        for p in sorted((stage/'visualizations').iterdir()):
            files.append(dict(file=p.relative_to(stage).as_posix(),sha256=sha(p),bytes=p.stat().st_size,role='visualization',instrument=None))
        for mode, filename in [('full','scores.csv'),('matched','matched_scores.csv')]:
            selected=[row for row in rows if row['evaluation']==mode]
            path=stage/filename
            columns=list(dict.fromkeys(key for row in selected for key in row))
            with path.open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(selected)
            files.append(dict(file=filename,sha256=sha(path),bytes=path.stat().st_size,role='scores',instrument=None))

        require(cv.load_sources(sources)==(items,excluded,provenance,reference,models),'Source results changed during export')
        manifest=dict(schema='music.delivery/1',composition_sha256=reference[0],original_filename=original.name,source_id=reference[1],model_sha256=models,source_runs=provenance,completed=records,excluded=excluded,files=files,diagnostics=diagnostics,score_filename_policy='Full-output normalized independent classifier means; scores describe mixes, not isolated replacement stems. Rounded to five decimal places in filenames; full precision in reports.',audio_policy='Byte-for-byte copies. No gain, clipping, trimming, resampling or conversion. Solo transformed mix and stem share one file. Overrange is flagged, not changed.',scope='Fingerprints of exported audio and optional diagnostic reports verified; other source artifacts are retained in the original checkpoints.')
        (stage/'export_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(not output.exists(),'Output already exists')
        stage.rename(output)
    return dict(output=str(output),completed=len(records),excluded=excluded,audio_files=sum(f['role'] in ('original_mix','transformed_mix','replacement_stem') for f in files),plots=plots['plots'],files=len(files)+1,overrange=[r['instrument'] for r in records if r['mix_above_full_scale']])


## @brief Execute the command-line entry point.
# @param argv Command-line arguments.
# @return Process exit status.
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--source',nargs='+',action='append',required=True,metavar='RUN_OR_INSTRUMENT')
    parser.add_argument('--diagnostics',action='store_true',help='Include verified text reports, not native audio or copied soundbank samples')
    a=parser.parse_args(argv)
    try:
        print(json.dumps(export(a.output,a.original,a.source,a.diagnostics),indent=2));return 0
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        print('ERROR: '+str(exc),file=sys.stderr);return 1


if __name__=='__main__':
    raise SystemExit(main())
