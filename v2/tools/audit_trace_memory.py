"""Replay/release saved trace allocations; no camera/NPU and no speed claims."""
import argparse,ctypes as ct,gc,json,os
from pathlib import Path


class Mallinfo2(ct.Structure):
    _fields_=[(name,ct.c_size_t) for name in ('arena','ordblks','smblks','hblks','hblkhd','usmblks','fsmblks','uordblks','fordblks','keepcost')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    lib=ct.CDLL(None);lib.mallinfo2.argtypes=[];lib.mallinfo2.restype=Mallinfo2
    lib.malloc_trim.argtypes=[ct.c_size_t];lib.malloc_trim.restype=ct.c_int
    page=os.sysconf('SC_PAGE_SIZE')
    def snapshot(label):
        m=lib.mallinfo2()
        return dict(label=label,rss_bytes=int(Path('/proc/self/statm').read_text().split()[1])*page,
                    allocated_bytes=int(m.uordblks+m.hblkhd),cached_free_arena_bytes=int(m.fordblks))
    gc.collect();samples=[snapshot('initial')]
    for index in range(3):
        rows=json.loads((a.input/'observations.json').read_text())
        previews=[]
        with (a.input/'preview.bgr').open('rb') as file:
            while True:
                data=file.read(650*130*3)
                if not data:break
                previews.append(data)
        loaded=snapshot(f'loaded-{index}');loaded.update(rows=len(rows),preview_bytes=sum(map(len,previews)));samples.append(loaded)
        rows.clear();previews.clear();del rows,previews,data
        gc.collect();samples.append(snapshot(f'released-{index}'))
    samples.append(snapshot('before-trim'))
    trimmed=bool(lib.malloc_trim(0));samples.append(snapshot('after-trim'))
    result=dict(scope='saved Python trace/preview allocations only; not camera/NPU lifetime',samples=samples,trimmed=trimmed)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
