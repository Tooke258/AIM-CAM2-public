"""Loopback-only box review with disk persistence. No camera/model/training imports."""
import argparse,copy,hashlib,json,math,os,shutil,tempfile,threading,uuid
from datetime import datetime,timezone
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs


class ConflictError(ValueError):pass
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def atomic_json(path,value):
    fd,name=tempfile.mkstemp(prefix='.review-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


class ReviewStore:
    def __init__(self,pool):
        self.pool=Path(pool).resolve();self.lock=threading.RLock();self.path=self.pool/'annotations-reviewed.json'
        manifest=self.pool/'manifest.json';self.manifest_sha=sha(manifest)
        value=json.loads(manifest.read_text(encoding='utf-8-sig'))
        if value.get('schema')!='aim-yolo-unlabelled-pool-v1':raise ValueError('Unsupported candidate manifest')
        self.samples={}
        for sample in value['samples']:
            if sample['sample_id'] in self.samples:raise ValueError('Duplicate sample ID')
            if sample['role']!='unlabelled_candidate':raise ValueError('Frozen/test images cannot enter annotation pool')
            image=(self.pool/sample['image']).resolve()
            if not image.is_relative_to(self.pool/'images') or not image.is_file():raise ValueError('Image outside candidate folder')
            self.samples[sample['sample_id']]=sample
        self.data=dict(schema='aim-human-box-review-v1',manifest_sha256=self.manifest_sha,revision=0,records={})
        if self.path.exists():
            self.data=json.loads(self.path.read_text(encoding='utf-8'))
            if self.data.get('schema')!='aim-human-box-review-v1' or self.data.get('manifest_sha256')!=self.manifest_sha:
                raise ValueError('Review file does not match manifest; refusing reset')
            for sid,record in self.data['records'].items():self.validate(sid,record)

    def image(self,sid):
        if sid not in self.samples:raise KeyError('Unknown sample')
        return self.pool/self.samples[sid]['image']

    def validate(self,sid,value):
        if sid not in self.samples:raise ValueError('Unknown or frozen sample')
        status=value.get('status');boxes=value.get('boxes')
        if status not in ('draft','positive','empty','skip'):raise ValueError('Unknown review status')
        if boxes is None:boxes=[]
        if not isinstance(boxes,list) or len(boxes)>64:raise ValueError('Invalid boxes')
        w,h=self.samples[sid]['image_size'];clean=[]
        for box in boxes:
            if not isinstance(box,list) or len(box)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box):
                raise ValueError('Finite xyxy box required')
            x0,y0,x1,y1=box
            if not 0<=x0<x1<=w or not 0<=y0<y1<=h or min(x1-x0,y1-y0)<1:raise ValueError('Box outside image or too small')
            clean.append([float(v) for v in box])
        if status=='positive' and (not clean or value.get('all_balls_confirmed') is not True):
            raise ValueError('Positive review requires boxes and confirmation of all balls')
        if status=='empty' and (clean or value.get('empty_confirmed') is not True):
            raise ValueError('Empty negative requires explicit no-ball confirmation and no boxes')
        if status=='skip' and clean:raise ValueError('Skipped image cannot have training boxes')
        note=value.get('note','')
        if not isinstance(note,str) or len(note)>1000:raise ValueError('Note must be at most 1000 characters')
        return dict(status=status,boxes=clean,all_balls_confirmed=status=='positive',empty_confirmed=status=='empty',note=note)

    def state(self):
        with self.lock:
            counts={k:0 for k in ('pending','draft','positive','empty','skip')};items=[]
            for sid,s in self.samples.items():
                record=self.data['records'].get(sid);status=record['status'] if record else 'pending';counts[status]+=1
                draft=self.pool/'drafts'/(sid+'.json')
                priority=json.loads(draft.read_text()).get('priority','unknown') if draft.exists() else 'unknown'
                items.append(dict(sample_id=sid,status=status,priority=priority,source_session=s['source_session']))
            return dict(revision=self.data['revision'],counts=counts,samples=items,training_started=False)

    def item(self,sid):
        with self.lock:
            sample=self.samples[sid];draft=self.pool/'drafts'/(sid+'.json')
            proposals=json.loads(draft.read_text()).get('detector_proposals',[]) if draft.exists() else []
            return dict(revision=self.data['revision'],sample=sample,proposals=proposals,
                        review=copy.deepcopy(self.data['records'].get(sid)),image_url='/image/'+sid)

    def save(self,sid,value,revision):
        with self.lock:
            if type(revision) is not int or revision!=self.data['revision']:raise ConflictError('Revision changed; reload before saving')
            clean=self.validate(sid,value)
            if sha(self.image(sid))!=self.samples[sid]['image_sha256']:raise ConflictError('Source image changed')
            updated=copy.deepcopy(self.data);updated['revision']+=1
            updated['records'][sid]=dict(clean,sample_id=sid,image_sha256=self.samples[sid]['image_sha256'],reviewed_utc=utc())
            atomic_json(self.path,updated)  # Memory is committed only after a successful disk save.
            self.data=updated
            return dict(saved=True,revision=updated['revision'],record=copy.deepcopy(updated['records'][sid]))

    def export(self):
        with self.lock:
            approved=[(sid,r) for sid,r in self.data['records'].items() if r['status'] in ('positive','empty')]
            if not approved:raise ValueError('No human-confirmed labels to export')
            # Verify all before creating output. Draft/skip/test frames are never exported.
            for sid,r in approved:
                self.validate(sid,r)
                if sha(self.image(sid))!=r['image_sha256']:raise ConflictError('Source image changed')
            out=self.pool/'exports'/('reviewed-'+uuid.uuid4().hex[:12]);(out/'images').mkdir(parents=True);(out/'labels').mkdir()
            manifest=[]
            for sid,record in approved:
                sample=self.samples[sid];w,h=sample['image_size'];lines=[]
                for x0,y0,x1,y1 in record['boxes']:
                    lines.append(f'0 {(x0+x1)/(2*w):.9f} {(y0+y1)/(2*h):.9f} {(x1-x0)/w:.9f} {(y1-y0)/h:.9f}')
                shutil.copy2(self.image(sid),out/'images'/(sid+'.png'))
                (out/'labels'/(sid+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
                manifest.append(dict(sample_id=sid,status=record['status'],split='unassigned',split_group=sample['split_group'],source_frame_id=sample['source_frame_id']))
            result=dict(state='human-reviewed-labels-only',images=len(manifest),split='unassigned',training_ready=False,
                        reason='Assign independent capture groups before creating training YAML',source_review_revision=self.data['revision'],samples=manifest)
            atomic_json(out/'manifest.json',result)
            return dict(directory=str(out),images=len(manifest),training_ready=False)


def make_server(store,port):
    page=Path(__file__).with_name('sample_box_review.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,status,value,content_type='application/json; charset=utf-8'):
            body=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            url=urlparse(self.path)
            try:
                if url.path=='/':return self.send(200,page,'text/html; charset=utf-8')
                if url.path=='/api/state':return self.send(200,store.state())
                if url.path=='/api/item':return self.send(200,store.item(parse_qs(url.query)['id'][0]))
                if url.path.startswith('/image/'):
                    return self.send(200,store.image(url.path.removeprefix('/image/')).read_bytes(),'image/png')
                return self.send(404,dict(error='Not found'))
            except (KeyError,ValueError):return self.send(404,dict(error='Unknown sample'))
        def do_POST(self):
            if self.headers.get('X-AIM-Review')!='1':return self.send(403,dict(error='Local review header required'))
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1000000:raise ValueError('Invalid request length')
                value=json.loads(self.rfile.read(size))
                if self.path=='/api/save':result=store.save(value['sample_id'],value['review'],value['revision'])
                elif self.path=='/api/export':result=store.export()
                else:return self.send(404,dict(error='Not found'))
                self.send(200,result)
            except ConflictError as error:self.send(409,dict(error=str(error)))
            except (ValueError,KeyError,TypeError) as error:self.send(400,dict(error=str(error)))
            except OSError as error:self.send(500,dict(error='Disk save failed: '+str(error)))
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool',type=Path,required=True);p.add_argument('--port',type=int,default=8767)
    a=p.parse_args();server=make_server(ReviewStore(a.pool),a.port)
    print(f'Box review: http://127.0.0.1:{server.server_address[1]}/ | saves to {a.pool}/annotations-reviewed.json',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=='__main__':main()
