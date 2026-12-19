"""Prepare unlabelled, source-grouped real-image candidates. Never exports training labels."""
from pathlib import Path
import argparse,hashlib,json
import cv2,numpy as np
from material_dataset import MaterialDataset,sha256_file

def digest_bytes(v):return hashlib.sha256(v).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sparse_ids(times,spacing_ns=500_000_000,max_frames=51):
    if not times:return []
    values=np.asarray(times,dtype=np.int64)
    if len(values)>1 and np.any(np.diff(values)<=0):raise ValueError('Increasing read-return times required')
    targets=np.arange(values[0],values[-1]+1,spacing_ns,dtype=np.int64)
    ids=np.unique(np.searchsorted(values,targets)).tolist()
    if len(ids)>max_frames:ids=[ids[i] for i in np.linspace(0,len(ids)-1,max_frames).round().astype(int)]
    return ids

def prepare(inventory,output,holdout_raw,holdout_index):
    inv=read(inventory);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir();(output/'drafts').mkdir()
    hmeta=[json.loads(s) for s in Path(holdout_index).read_text().splitlines() if s.strip()]
    hcount=len(hmeta);hbytes=1920*260*3//2
    if Path(holdout_raw).stat().st_size!=hcount*hbytes:raise ValueError('Held-out raw layout mismatch')
    hold=np.memmap(holdout_raw,np.uint8,mode='r').reshape(hcount,390,1920)
    forbidden={digest_bytes(v.tobytes()) for v in hold}
    held_payload=sha256_file(holdout_raw)
    holdout=dict(role='frozen_regression_only',raw_path=str(Path(holdout_raw).resolve()),
                 index_path=str(Path(holdout_index).resolve()),frames=hcount,raw_sha256=held_payload,
                 index_sha256=sha256_file(holdout_index),training_allowed=False,
                 exclusion='entire source session, including warmup and all frame derivatives')
    manifest=[];sources=[];pixel_seen={};rejected=[]
    for source in inv['sources']:
        directory=Path(source['directory']);s=dict(source)
        if source['payload_sha256']==held_payload:raise ValueError('Frozen regression source cannot enter the candidate pool')
        if source['kind']=='material':
            dataset=MaterialDataset(directory,verify_hashes=True);w,h=dataset.roi[2:]
            ids=sparse_ids([r['read_return_ns'] for r in dataset.rows]) if dataset.count>=60 else [dataset.count//2]
            raw=np.memmap(dataset.payload,np.uint8,mode='r').reshape(dataset.count,h*3//2,w)
            times={r['frame_id']:r['read_return_ns'] for r in dataset.rows}
            s['source_metadata']=dataset.meta
        elif source['kind']=='source_probe':
            meta=read(directory/'case.json');w,h=meta['source_size'];n=meta['frames']
            path=directory/'source.nv21'
            if sha256_file(path)!=source['payload_sha256'] or path.stat().st_size!=n*w*h*3//2:raise ValueError('Probe integrity failure')
            raw=np.memmap(path,np.uint8,mode='r').reshape(n,h*3//2,w);ids=[n//2]
            times={i:t['source_read_return_ns'] for i,t in enumerate(meta['timestamps'])};s['source_metadata']=meta
        else:raise ValueError('Unsupported candidate source')
        s['payload_hash_verified']=True;s['selected_source_frames']=ids;sources.append(s)
        for fid in ids:
            pixels=raw[fid];raw_sha=digest_bytes(pixels.tobytes())
            if raw_sha in forbidden:raise ValueError('A held-out raw frame was repackaged as a candidate')
            bgr=cv2.cvtColor(pixels,cv2.COLOR_YUV2BGR_NV21);pixel_sha=digest_bytes(bgr.tobytes())
            if pixel_sha in pixel_seen:
                rejected.append(dict(reason='exact_duplicate_decoded_pixels',source=source['directory'],frame=fid,retained_sample=pixel_seen[pixel_sha]));continue
            sid='P-'+source['payload_sha256'][:12]+'-F'+str(fid).zfill(6)
            if any(r['sample_id']==sid for r in manifest):raise ValueError('Sample ID collision')
            path=output/'images'/(sid+'.png')
            if not cv2.imwrite(str(path),bgr):raise OSError('PNG save failed')
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            row=dict(sample_id=sid,image='images/'+path.name,image_size=[w,h],image_sha256=sha256_file(path),
                decoded_pixel_sha256=pixel_sha,raw_frame_sha256=raw_sha,source_directory=source['directory'],
                source_payload_sha256=source['payload_sha256'],source_frame_id=fid,read_return_ns=times.get(fid),
                roi_xywh=source['roi'],source_session=source['session'],source_kind=source['kind'],
                source_settings=source['settings'],split_group=source['campaign'],split='unassigned',
                role='unlabelled_candidate',annotation_status='pending',annotation_boxes=None,training_eligible=False,
                quality=dict(mean_gray=float(gray.mean()),rgb_any_channel_255_fraction=float(np.any(bgr==255,axis=2).mean()),
                             laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_64F).var())),
                note='Source label and detector outputs are not ground truth. No empty label is implied.')
            manifest.append(row);pixel_seen[pixel_sha]=sid
    (output/'manifest.json').write_text(json.dumps(dict(schema='aim-yolo-unlabelled-pool-v1',samples=manifest),ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'source-inventory.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'frozen-holdout.json').write_text(json.dumps(holdout,indent=2),encoding='utf-8')
    (output/'duplicates.json').write_text(json.dumps(rejected,ensure_ascii=False,indent=2),encoding='utf-8')
    policy=dict(class_names={'0':'steel_ball'},box_definition='complete visible steel-ball outer body, not glint or pseudo-circle',
                pending_is_not_negative=True,empty_images_require_explicit_human_confirmation=True,
                split_unit='capture campaign; no frame-wise random split',
                independent_validation_campaign_available=len({r['split_group'] for r in manifest})>1,
                training_ready=False,labels_exported=0,training_started=False,new_capture_started=False,
                future_capture_needed=['independent hand/tool hard negatives','empty trough verified by operator',
                                      'actual fixed-mount motion including blur','independent validation campaign'])
    (output/'labeling-policy.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
    result=dict(source_sessions=len(sources),candidate_images=len(manifest),exact_duplicates_removed=len(rejected),
                source_frames_inventory=sum(s['frames'] for s in sources),training_ready_images=0,exported_labels=0,
                split_groups=sorted({r['split_group'] for r in manifest}),frozen_regression_frames=hcount,
                all_selected_sources_hash_verified=True,new_capture_started=False,training_started=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inventory','output','holdout-raw','holdout-index'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.inventory,a.output,a.holdout_raw,a.holdout_index),indent=2))
