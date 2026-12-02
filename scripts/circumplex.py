"""Export read-only Russell circumplex SVGs from completed swap evidence."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import math
import re
import sys
import textwrap
from pathlib import Path

MODELS = {'essentia_deam': ('DEAM / MusiCNN', '#1768ac'),
          'essentia_emomusic_vggish': ('EmoMusic / VGGish', '#b24b23')}
MODES = {'full': 'scores', 'matched': 'matched_scores'}
AXES = ('valence', 'arousal')


## @brief Require.
# @param ok Ok.
# @param message Message.
def require(ok, message):
    if not ok:
        raise ValueError(message)


## @brief Compute the SHA-256 fingerprint of a file.
# @param path Filesystem path.
# @return Hexadecimal SHA-256 digest.
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


## @brief Read.
# @param path Filesystem path.
# @return Result of read.
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


## @brief Validate scores.
# @param rows Rows to process.
# @return Mapping containing the computed records.
def validate_scores(rows):
    require(isinstance(rows, list) and len(rows) == len(MODELS), 'Expected two independent classifier rows')
    require({r['classifier_id'] for r in rows} == set(MODELS), 'Unexpected or duplicate classifier')
    for row in rows:
        for key in ('original_valence','original_arousal','transformed_valence','transformed_arousal','delta_valence','delta_arousal','delta_magnitude'):
            require(type(row[key]) in (int,float) and math.isfinite(row[key]), 'Invalid numeric score: '+key)
        for axis in AXES:
            require(math.isclose(row['transformed_'+axis]-row['original_'+axis], row['delta_'+axis], rel_tol=1e-10, abs_tol=1e-12), 'Delta does not match endpoints')
        require(math.isclose(math.hypot(row['delta_valence'],row['delta_arousal']),row['delta_magnitude'],rel_tol=1e-10,abs_tol=1e-12), 'Delta magnitude mismatch')
    return {r['classifier_id']:r for r in rows}


## @brief Handle original points.
# @param rows Rows to process.
# @return Mapping containing the computed records.
def original_points(rows):
    return {key: tuple(r['original_'+a] for a in AXES) for key,r in rows.items()}


## @brief Merge explicit subsets of runs for one source, rejecting duplicates and mismatched baselines.
# @param sources Sources.
# @return Tuple containing the resulting values.
def load_sources(sources):
    """Merge explicit subsets of runs for one source, rejecting duplicates and mismatched baselines."""
    items=[]; excluded=[]; provenance=[]; reference=None; baseline=None; seen=set(); models=None; locked=None
    for source in sources:
        run=Path(source[0]).resolve(strict=True)
        manifest=run/'run.json'; summary=run/'summary.json'; compat=run/'compatibility.json'
        m=read(manifest); s=read(summary); c=read(compat)
        require(m['schema']=='music.swap-set/1' and s['schema']=='music.swap-set-summary/1','Unexpected run schema')
        key=(m['composition_sha256'],m['source_id'])
        require(reference is None or key==reference,'Use only one composition and selected source per export')
        reference=key
        locks={k:m['inputs'][m[k]] for k in ('selection','performance')}
        require(all(re.fullmatch('[0-9a-f]{64}',v) for v in locks.values()),'Invalid selection or performance fingerprint')
        require(locked is None or locked==locks,'Selection or recognized performance differs')
        locked=locks

        model_root=Path(m['models'])
        fingerprints={Path(p).name:h for p,h in m['inputs'].items() if Path(p).parent==model_root}
        require(len(fingerprints)==4,'Expected four model fingerprints')
        require(models is None or models==fingerprints,'Different classifier model fingerprints')
        models=fingerprints
        by_id={r['instrument']:r for r in s['results']}
        require(len(by_id)==len(s['results']),'Duplicate summary result')
        plans={p['id']:p for p in c['instruments']}
        selected=source[1:] or m['instruments']
        provenance.append(dict(run=str(run),run_sha256=digest(manifest),summary_sha256=digest(summary),compatibility_sha256=digest(compat),selected=list(selected),selection_sha256=locks["selection"],performance_sha256=locks["performance"]))
        for instrument in selected:
            require(re.fullmatch('[a-z0-9_]+',instrument) and instrument in m['instruments'],'Unknown instrument: '+instrument)
            require(instrument not in seen,'Duplicate selected instrument: '+instrument)
            seen.add(instrument)
            r=by_id.get(instrument)
            if r is None or r['status']!='complete':
                excluded.append(dict(instrument=instrument,status=r['status'] if r else 'missing',reason=r.get('error') if r else 'No result'))
                continue
            attempt=Path(r['attempt']).name
            require(re.fullmatch(r'attempt_\d+',attempt),'Invalid attempt name')
            result=run/instrument/attempt/'result.json'
            require(read(result)==r,'Summary differs from saved result: '+instrument)
            require(r['identity']==dict(instrument=instrument,run_sha256=digest(manifest),plan=plans[instrument]),'Result identity mismatch: '+instrument)
            modes={mode:validate_scores(r[field]) for mode,field in MODES.items()}
            for rows in modes.values():
                points=original_points(rows)
                require(baseline is None or baseline==points,'Original scores differ across selected results')
                baseline=points
            items.append(dict(instrument=instrument,name=plans[instrument].get('name',instrument),result_sha256=digest(result),run=str(run),attempt=attempt,full=modes['full'],matched=modes['matched'],original_duration_seconds=r['original_duration_seconds'],transformed_duration_seconds=r['transformed_duration_seconds'],tail_modes=sorted({p["tail_mode"] for p in plans[instrument].get("passes",[])}),release_overrides_ms=sorted({p["release_override_ms"] for p in plans[instrument].get("passes",[]) if "release_override_ms" in p})))
    require(items,'No completed results to visualize')
    return items, excluded, provenance, reference, models


## @brief Handle axis limit.
# @param items Items.
# @return Result of axis limit.
def axis_limit(items):
    max_value=max(abs(r[p+'_'+axis]) for i in items for mode in MODES for r in i[mode].values() for p in ('original','transformed') for axis in AXES)

    return max(1.,math.ceil(max_value*2)/2)


## @brief Handle fmt.
# @param v V.
# @return Resulting string.
def fmt(v):
    return f'{v:.5f}'


## @brief Handle svg plot.
# @param item Item.
# @param mode Mode.
# @param keys Keys.
# @param limit Maximum permitted value or count.
# @param source_id Source id.
# @return Result of svg plot.
def svg_plot(item, mode, keys, limit, source_id):
    W,H=820,825; left,top,size=175,160,470; center=left+size/2; mid=top+size/2
    ## @brief Handle x.
    # @param v V.
    # @return Result of x.
    def x(v):return center+v/limit*size/2
    ## @brief Handle y.
    # @param v V.
    # @return Result of y.
    def y(v):return mid-v/limit*size/2
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img">', '<rect width="100%" height="100%" fill="#ffffff"/>', '<g font-family="Arial, Helvetica, sans-serif" fill="#192635">']
    ## @brief Handle text.
    # @param xp Xp.
    # @param yp Yp.
    # @param value Value to process.
    # @param sz Sz.
    # @param anchor Anchor.
    # @param extra Extra.
    def text(xp,yp,value,sz=14,anchor='start',extra=''):
        parts.append(f'<text x="{xp:.3f}" y="{yp:.3f}" font-size="{sz}" text-anchor="{anchor}" {extra}>{html.escape(str(value))}</text>')
    ## @brief Handle line.
    # @param x1 X1.
    # @param y1 Y1.
    # @param x2 X2.
    # @param y2 Y2.
    # @param color Color.
    # @param width Width.
    # @param extra Extra.
    def line(x1,y1,x2,y2,color,width=1,extra=''):
        parts.append(f'<line x1="{x1:.4f}" y1="{y1:.4f}" x2="{x2:.4f}" y2="{y2:.4f}" stroke="{color}" stroke-width="{width}" {extra}/>')
    text(32,36,'Russell circumplex · original → transformed',24,extra='font-weight="bold"')
    release=item.get('release_overrides_ms',[])
    instrument_label=item['name']+(' ('+', '.join(map(str,release))+' ms release)' if release else '')
    text(32,63,instrument_label+'  |  '+('Full output' if mode=='full' else 'Matched duration'),18,extra='font-weight="bold"')
    for idx,s in enumerate(textwrap.wrap(source_id,95)[:2]):text(32,85+idx*17,s,12,extra='fill="#526071"')
    text(center,137,'Higher arousal',14,'middle'); text(center,top+size+47,'Lower arousal',14,'middle')
    text(33,mid-6,'Negative',13);text(33,mid+12,'valence',13);text(665,mid-6,'Positive',13);text(665,mid+12,'valence',13)
    parts.append(f'<rect x="{left}" y="{top}" width="{size}" height="{size}" fill="#f8fafc" stroke="#c6d0db"/>')
    if limit>1:
        parts.append(f'<rect x="{x(-1):.4f}" y="{y(1):.4f}" width="{size/limit:.4f}" height="{size/limit:.4f}" fill="#ffffff" stroke="#8191a2" stroke-dasharray="5 4"/>')
    parts.append(f'<circle cx="{center}" cy="{mid}" r="{size/2/limit:.4f}" fill="none" stroke="#c6d0db" stroke-width="1.2"/>')
    for tick in (-limit,-limit/2,0.,limit/2,limit):
        col='#8896a5' if tick==0 else '#e0e6ec'
        line(x(tick),top,x(tick),top+size,col,1.4 if tick==0 else 1)
        line(left,y(tick),left+size,y(tick),col,1.4 if tick==0 else 1)
        text(x(tick),top+size+19,f'{tick:g}',12,'middle');text(left-9,y(tick)+4,f'{tick:g}',12,'end')
    for xp,yp,label in [(left+9,top+18,'Activated unpleasant'),(left+size-9,top+18,'Activated pleasant'),(left+9,top+size-9,'Deactivated unpleasant'),(left+size-9,top+size-9,'Deactivated pleasant')]:
        text(xp,yp,label,10,'start' if xp<center else 'end',extra='fill="#657588"')
    for idx,key in enumerate(keys):
        row=item[mode][key];label,color=MODELS[key]
        a,b=x(row['original_valence']),y(row['original_arousal']); c,d=x(row['transformed_valence']),y(row['transformed_arousal'])

        dist=math.hypot(c-a,d-b)
        if dist>0:
            line(a,b,c,d,color,2.6)
            ux,uy=(c-a)/dist,(d-b)/dist; length=min(11,dist*.42); width=length*.47
            points=[(c,d),(c-length*ux+width*uy,d-length*uy-width*ux),(c-length*ux-width*uy,d-length*uy+width*ux)]
            parts.append('<polygon points="'+' '.join(f'{px:.4f},{py:.4f}' for px,py in points)+f'" fill="{color}"/>')
        parts.append(f'<circle cx="{a:.4f}" cy="{b:.4f}" r="5" stroke="{color}" stroke-width="2" fill="#ffffff"/>')
        parts.append(f'<circle cx="{c:.4f}" cy="{d:.4f}" r="3" fill="{color}"/>')
        base=704+idx*38
        text(32,base,label,14,extra=f'fill="{color}" font-weight="bold"')
        text(248,base,f"({fmt(row['original_valence'])}, {fmt(row['original_arousal'])}) → ({fmt(row['transformed_valence'])}, {fmt(row['transformed_arousal'])})",13)
        text(248,base+16,f"ΔV {fmt(row['delta_valence'])}   ΔA {fmt(row['delta_arousal'])}",12,extra='fill="#526071"')
    note='Open circle: original   ·   Filled endpoint: transformed   ·   coordinates: (valence, arousal)'
    text(32,793,note,12);text(32,811,'Normalized classifier means; no ensemble. '+('Axes expanded beyond ±1; predictions retained.' if limit>1 else 'Axes: −1 to +1.'),12,extra='fill="#526071"')
    parts.append('</g></svg>');return '\n'.join(parts)+'\n'


## @brief Export.
# @param output Output destination or result container.
# @param sources Sources.
# @param combined Combined.
# @return Mapping containing the computed records.
def export(output,sources,combined=True):
    items,excluded,provenance,reference,models=load_sources(sources)
    output=Path(output).resolve()
    for p in provenance:
        run=Path(p['run']);require(output!=run and run not in output.parents,'Output must be outside source run')
    limit=axis_limit(items)
    output.mkdir(parents=True,exist_ok=False)
    files=[]
    for item in items:
        for mode in MODES:
            for label,keys in [(key,[key]) for key in MODELS]+([('combined',list(MODELS))] if combined else []):
                file=output/f"{item['instrument']}__{mode}__{label}.svg"
                file.write_text(svg_plot(item,mode,keys,limit,reference[1]),encoding='utf-8')
                files.append(dict(file=file.name,sha256=digest(file),instrument=item['instrument'],evaluation=mode,classifiers=keys))
    result=dict(schema='music.circumplex-export/1',composition_sha256=reference[0],source_id=reference[1],model_sha256=models,axis_limit=limit,nominal_axis_limit=1,source_runs=provenance,completed=items,excluded=excluded,files=files,scope='Saved result identity and score checks; does not rerun audio or MER or rehash all audio artifacts')
    (output/'visualization.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(output=str(output),instruments=len(items),plots=len(files),excluded=excluded,axis_limit=limit)


## @brief Execute the command-line entry point.
# @param argv Command-line arguments.
# @return Process exit status.
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',nargs='+',action='append',required=True,metavar='RUN_OR_INSTRUMENT',help='Run path followed optionally by instrument IDs; repeat for another run of the same source')
    parser.add_argument('--no-combined',action='store_true')
    a=parser.parse_args(argv)
    try:
        print(json.dumps(export(a.output,a.source,not a.no_combined),indent=2));return 0
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        print('ERROR: '+str(exc),file=sys.stderr);return 1


if __name__=='__main__':
    raise SystemExit(main())
