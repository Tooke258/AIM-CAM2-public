"""Offline same-pixel, same-proposal identity-policy experiment. No board I/O.

Cached per-frame PC ONNX results are not an asynchronous NPU implementation.
All policy times exclude cached inference. The existing production App is not
changed, and no unreviewed point is scored as a correct physical observation.
"""
import argparse
from dataclasses import asdict
import hashlib,json,math,time
from pathlib import Path
import cv2,numpy as np
from glint_priority_tracker import GlintPriorityTracker,GlintPriorityConfig
from glint_identity_tracker import GlintIdentityTracker,GlintIdentityConfig,GlintIdentityGuard
from replay_dataset import ReplayDataset,read_jsonl,pixel_sha256,summarize_rows,statistics
from roi_geometry import scene_for_roi
from tracking_replay_metrics import compare_rows,review_candidates


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def run(args):
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    with ReplayDataset(args.dataset) as source:
        cache=read_jsonl(args.cache)
        if len(cache)!=source.count:raise ValueError('Cache frame count mismatch')
        roi=source.roi;scene=scene_for_roi(roi)
        corridor=[scene[0]-roi[0],scene[1]-roi[1],scene[2]-roi[0],scene[3]-roi[1]]
        policies=dict(
            v3_cached=GlintPriorityTracker(corridor,config=GlintPriorityConfig(nominal_frame_interval_s=1/source.fps)),
            box_geometry=GlintIdentityTracker(corridor,config=GlintIdentityConfig(use_history=False,nominal_frame_interval_s=1/source.fps)),
            box_identity=GlintIdentityTracker(corridor,config=GlintIdentityConfig(nominal_frame_interval_s=1/source.fps)),
            guarded_v3=GlintIdentityGuard(corridor,nominal_frame_interval_s=1/source.fps))
        streams={k:[] for k in policies}
        def full(p):return [p[0]+roi[0],p[1]+roi[1]] if p is not None else None
        def fullbox(b):return [b[0]+roi[0],b[1]+roi[1],b[2]+roi[0],b[3]+roi[1]] if b is not None else None
        for i,(sample,raw) in enumerate(source.frames()):
            proposal=cache[i]
            fid,pts=sample['frame_id'],sample['read_return_ns']
            if (proposal.get('frame'),proposal.get('pts'))!=(fid,pts) or proposal.get('input_identity')!=source.identity or proposal.get('pixel_sha256')!=pixel_sha256(raw):
                raise ValueError('Cache does not match exact source pixels/time/identity')
            begin=time.perf_counter_ns();bgr=cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21);conversion=(time.perf_counter_ns()-begin)/1e6
            proposals=[b for b in proposal['candidates'] if b['confidence']>=.35]
            diagnostic=max(proposals,key=lambda b:b['confidence'])['box'] if proposals else None
            for name,policy in policies.items():
                begin=time.perf_counter_ns()
                if name=='v3_cached':r=policy.step(bgr,fid,pts,async_yolo=lambda *_:dict(status='exact_cached',result=proposal))
                else:r=policy.step(bgr,fid,pts,proposal=proposal)
                elapsed=(time.perf_counter_ns()-begin)/1e6
                streams[name].append(dict(schema='aim-tracking-replay-row-v1',strategy=name,frame_id=fid,read_return_ns=pts,
                    point_full=full(r['raw_glint_center']),state=r['state'],stage=r['stage'],reason=r['reason'],
                    chosen_box=fullbox(r.get('support_box')),diagnostic_ball_box_full=fullbox(diagnostic),
                    algorithm_ms=elapsed,frame_conversion_ms=conversion,evidence=r,
                    evidence_coordinate_space='ROI local; point_full is full-source',prediction_used=False,
                    ball_center_valid=False,angle_valid=False,identity_qualified=False))
        comparisons={}
        names=list(streams)
        for i,name in enumerate(names):
            for other in names[i+1:]:comparisons[name+'__'+other]=compare_rows(streams[name],streams[other])
        cases=review_candidates(streams,comparisons)
        # Box-supported tracking is the normal stage in these two policies.
        # Do not mark every successful frame as a new acquisition.
        for name in ('box_geometry','box_identity','guarded_v3'):
            last_epoch=None
            for row in streams[name]:
                fid=row['frame_id']
                if fid in cases:cases[fid].discard(name+':reacquire-or-acquire')
                epoch=row['evidence'].get('identity_epoch',0)
                if last_epoch is not None and epoch>last_epoch:
                    cases.setdefault(fid,set()).add(name+':new-identity-epoch')
                last_epoch=epoch
        cases={f:t for f,t in cases.items() if t}
        for name,rows in streams.items():
            (args.output/(name+'.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf-8')
        by_frame={r['frame_id']:r for r in source.rows}
        template=[dict(frame_id=f,read_return_ns=by_frame[f]['read_return_ns'],input_identity=source.identity,
                       triggers=sorted(t),review_status='unreviewed',reference_kind=None,
                       glint_visible=None,glint_region_full_xyxy=None,comment='') for f,t in sorted(cases.items())]
        (args.output/'review-template.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in template),encoding='utf-8')
        source.verify_unchanged()
        summary=dict(input=source.manifest(),cached_model_results_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
            cache_exact_pixels_verified=True,algorithms={n:summarize_rows(r) for n,r in streams.items()},
            configs={n:asdict(p.config) for n,p in policies.items()},pairwise=comparisons,
            review_cases=len(cases),physical_identity_ground_truth=False,cam2_contacted=False,
            timing_scope='PC policy only, same-frame cached model excluded; not parallel NPU or deployment timing')
        write(args.output/'summary.json',summary)
        if not args.no_video:
            from render_tracking_replay import render
            shown={n:streams[n] for n in ('v3_cached','box_geometry','guarded_v3')}
            render(source,shown,args.output/'comparison.mp4',cases,presentation=dict(
                identity_zoom=True,timing_label='PC policy',titles=dict(
                    v3_cached='V3 recovery / same cached PC model',box_geometry='Near-axis box geometry / missing if ambiguous',
                    guarded_v3='Identity guard / AMBER = unresolved candidate only'),
                footer='SAME-FRAME MODEL CACHE, INFERENCE EXCLUDED | CANDIDATE IDENTITY, NOT TRUTH | READ != EXPOSURE'))
        print(json.dumps(dict(output=str(args.output),frames=source.count,
            current={n:v['current_observations'] for n,v in summary['algorithms'].items()},review_cases=len(cases))))
        return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--no-video',action='store_true')
    run(p.parse_args())


if __name__=='__main__':main()
