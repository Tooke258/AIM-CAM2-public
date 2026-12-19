"""Optional current-frame active-glint evidence for ambiguous coarse boxes.

Only one current glint identity may disambiguate. Multiple boxes can represent
one identity only with identical component evidence and pairwise geometry.
Zero or multiple distinct passing identities remain ambiguous. Explicit active mode
instead requires a glint for every retained high-score proposal, even a unique
one. Motion gating still runs afterward; no brightness overrides that gate.
"""
import math
from itertools import combinations
from white_glint import detect_white_glint


def same_glint_hypothesis(left,right):
    """Conservative duplicate evidence, not proximity-only identity selection."""
    a,ga=left;b,gb=right
    sa,sb=ga.get('selected'),gb.get('selected')
    if not sa or not sb:return False
    try:
        if sa['area_px']!=sb['area_px'] or sa['area_px']<=0 or sa['peak']!=sb['peak']:return False
        if len(sa['box'])!=4 or list(sa['box'])!=list(sb['box']) or not all(math.isfinite(v) for v in sa['box']):return False
        if not all(math.isfinite(v) for v in [sa['mass'],sb['mass']]):return False
        if not math.isclose(sa['mass'],sb['mass'],rel_tol=1e-9,abs_tol=1e-6) or sa['mass']<=0:return False
        for pa,pb in [(ga['center'],gb['center']),(sa['center'],ga['center']),(sb['center'],gb['center'])]:
            if len(pa)!=2 or len(pb)!=2 or not all(math.isfinite(v) for v in [*pa,*pb]):return False
            if math.hypot(pa[0]-pb[0],pa[1]-pb[1])>1e-6:return False
        aa,bb=a['box'],b['box']
        if len(aa)!=4 or len(bb)!=4 or not all(math.isfinite(v) for v in [*aa,*bb]):return False
        aw,ah=aa[2]-aa[0],aa[3]-aa[1];bw,bh=bb[2]-bb[0],bb[3]-bb[1]
        if min(aw,ah,bw,bh)<=0:return False
        if not all(box[0]<=ga['center'][0]<box[2] and box[1]<=ga['center'][1]<box[3] for box in [aa,bb]):return False
        area_a,area_b=aw*ah,bw*bh
        overlap=max(0.,min(aa[2],bb[2])-max(aa[0],bb[0]))*max(0.,min(aa[3],bb[3])-max(aa[1],bb[1]))
        if overlap/(area_a+area_b-overlap)<.5 or min(area_a,area_b)/max(area_a,area_b)<.5:return False
        distance=math.hypot((aa[0]+aa[2]-bb[0]-bb[2])/2,(aa[1]+aa[3]-bb[1]-bb[3])/2)
        return distance<=.15*min(aw,ah,bw,bh)
    except (KeyError,TypeError,ValueError,ZeroDivisionError):
        return False

def disambiguate_glint(image,candidates,config,require_current=False,detector=detect_white_glint,merge_shared=True):
    tested=[c for c in candidates if c['confidence']>=.35]
    info=dict(applied=False,reason='not_multiple_high_confidence_candidates',tested=[],unique_glint=False)
    if len(tested)<(1 if require_current else 2):return candidates,info,[]
    probes=[(c,detector(image,c,config)) for c in tested]
    passing=[c for c,g in probes if g['center'] is not None]
    passing_probes=[(c,g) for c,g in probes if g['center'] is not None]
    shared=merge_shared and 1<len(passing_probes)<=8 and all(same_glint_hypothesis(a,b) for a,b in combinations(passing_probes,2))
    original_passing=len(passing)
    if shared:passing=passing[:1]  # Preserve one original object and its cached current-frame measurement.
    info=dict(applied=True,reason='shared_component_duplicate_boxes' if shared else ('unique_current_glint' if len(passing)==1 else 'no_unique_current_glint'),unique_glint=len(passing)==1,
        passing_boxes=original_passing,duplicate_boxes_removed=original_passing-1 if shared else 0,
        tested=[dict(box=c['box'],confidence=c['confidence'],reason=g['reason'],glint=g['center'],peak=g.get('peak'),selected_area_px=g.get('selected',{}).get('area_px'),component_box=g.get('selected',{}).get('box'),component_mass=g.get('selected',{}).get('mass')) for c,g in probes])
    # Low-score proposals are kept as records; TargetLock cannot accept them.
    selected=[c for c in candidates if c['confidence']<.35 or c is passing[0]] if len(passing)==1 else candidates
    if require_current:
        selected=[c for c in candidates if c['confidence']<.35 or any(c is p for p in passing)]
        info.update(reason='required_current_glint_deduplicated' if shared else 'required_current_glint',passing_candidates=len(passing),current_glint_required=True)
    return selected,info,probes
