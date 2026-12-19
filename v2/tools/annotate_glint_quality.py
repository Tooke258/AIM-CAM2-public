"""Attach offline support warnings to frozen raw outputs without changing them."""
import argparse,json,hashlib,shutil
from pathlib import Path
from collections import Counter
import av,cv2
from white_glint import GlintConfig
from glint_support_quality import glint_support_quality

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['root','audit','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(exist_ok=False);rows=read(a.audit/'observations.json');model=read(a.audit/'desk-model.frozen.json');config=GlintConfig(**model['detector_config']);counts=Counter()
    with av.open(str(a.root/'source.mp4')) as c:
        for i,f in enumerate(c.decode(video=0)):
            r=rows[i];assert f.pts==r['pts'];q=glint_support_quality(f.to_ndarray(format='bgr24'),r['chosen_coarse'],r['glint'],config);r['support_quality']=q;counts.update(q['warnings'])
    assert i+1==len(rows)
    (a.output/'observations.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for name in ['audit-frozen.json','desk-model.frozen.json']:shutil.copy2(a.audit/name,a.output/name)
    metadata=dict(scope=__doc__,frames=len(rows),input_sha256=sha(a.audit/'observations.json'),source_sha256=sha(a.root/'source.mp4'),raw_centers_modified=False,
        algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ['annotate_glint_quality.py','glint_support_quality.py']},warnings=dict(counts),warned_outputs=sum(bool(r['support_quality']['warnings']) for r in rows),
        component_reconstruction_failures=sum(r['support_quality']['reason']=='component_mismatch' for r in rows))
    (a.output/'quality-summary.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata),flush=True)

if __name__=='__main__':main()
