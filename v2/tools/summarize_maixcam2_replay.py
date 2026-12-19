"""Summarize fixed-input CAM2 replay results without machine-learning dependencies."""
import argparse
import json
import math
from pathlib import Path


def quantile(values, q=.95):
    values=sorted(values)
    if not values:
        return None
    index=(len(values)-1)*q
    lo=int(index)
    hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(index-lo)


def summarize(data, threshold=.20):
    positive=negative=hit=wrong=false=0
    errors=[]
    along=[]
    negative_types={}
    scores=[]
    for row in data['frames']:
        best=max(row['candidates'],key=lambda b:b['confidence'],default=None)
        if best and best['confidence']<threshold:
            best=None
        if best:
            scores.append(best['confidence'])
        if row['box'] is None:
            negative+=1
            false+=best is not None
            kind=row.get('negative_type') or 'unspecified'
            stats=negative_types.setdefault(kind,dict(total=0,false=0))
            stats['total']+=1
            stats['false']+=best is not None
            continue
        positive+=1
        if best:
            b=best['box']; g=row['box']
            dx=(b[0]+b[2]-g[0]-g[2])/2
            dy=(b[1]+b[3]-g[1]-g[3])/2
            error=math.hypot(dx,dy)
            hit+=error<=8
            wrong+=error>8
            if error<=8:
                errors.append(error)
                along.append(abs(dx))
    tiles=[t for row in data['frames'] for t in row['tile_ms']]
    forward=[t for row in data['frames'] for t in row.get('forward_ms',[])]
    decode=[t for row in data['frames'] for t in row.get('decode_ms',[])]
    return dict(threshold=threshold,positives=positive,negatives=negative,correct_roi=hit,
                wrong_roi=wrong,false_on_negative=false,negative_types=negative_types,
                center_error_p95_px=quantile(errors),center_error_median_px=quantile(errors,.5),
                along_x_error_p95_px=quantile(along),tile_ms_p50=quantile(tiles,.5),
                tile_ms_p95=quantile(tiles),four_tiles_ms_p95=quantile([sum(r['tile_ms']) for r in data['frames']]),
                forward_ms_p95=quantile(forward),decode_ms_p95=quantile(decode),
                minimum_best_confidence=min(scores) if scores else None,load_ms=data['load_ms'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result={}
    for file in sorted(a.input.glob('*.json')):
        if 'smoke' in file.name:
            continue
        data=json.loads(file.read_text())
        if not isinstance(data,dict) or 'frames' not in data:
            continue
        value=dict(family=data['family'],decoder=data.get('decoder','sdk'),
                   integer_boxes=data.get('integer_boxes',True),
                   fixed_0_20=summarize(data,.20),selected_0_25=summarize(data,.25))
        result[file.stem]=value
        stats=value['fixed_0_20']
        print(file.stem, json.dumps(stats),flush=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
