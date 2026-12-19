"""Independent direct-view Malus checks, camera-ray checks, and real CUDA render smoke."""
import argparse
import json
from pathlib import Path
import numpy as np
import mitsuba as mi
mi.set_variant('cuda_ad_spectral_polarized')
from mitsuba_scene import analyzer,render_stokes,scene_dict,camera_check,truth,CV_ROTATION,ORIGIN


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    T=mi.ScalarTransform4f
    def direct(angles):
        data=dict(type='scene',integrator=dict(type='stokes',integrator=dict(type='volpath',max_depth=12)),
            sensor=dict(type='perspective',fov=.1,near_clip=.00001,film=dict(type='hdrfilm',width=8,height=8,pixel_format='rgb',rfilter=dict(type='box'))),
            light=dict(type='rectangle',to_world=T.translate([0,0,3])@T.rotate([0,1,0],180),emitter=dict(type='area',radiance=1.)))
        for i,angle in enumerate(angles):data[f'filter{i}']=dict(type='rectangle',to_world=T.translate([0,0,2-i*.5]),bsdf=dict(type='polarizer',theta=angle))
        return render_stokes(mi.load_dict(data),1024,258)
    raw=direct([]);one=direct([0]);base=float(np.mean(raw[0]));values=[]
    for angle in [0,30,45,60,90]:
        two=direct([0,angle]);expected=.5*np.cos(np.deg2rad(angle))**2
        physical=float(np.mean(two[0])/base);virtual=float(np.mean(analyzer(one,angle))/base)
        # Sensor and pane bases are independently checked by comparing physical and virtual analyzers.
        assert abs(physical-expected)<.006,(angle,physical,expected)
        assert abs(virtual-physical)<.006,(angle,virtual,physical)
        values.append(dict(angle_deg=angle,expected=expected,physical=physical,stokes_analyzer=virtual))
    assert abs(float(np.mean(one[0])/base)-.5)<.006
    assert float(np.max(abs(raw[1:])))<1e-7
    scene=mi.load_dict(scene_dict());check=camera_check(scene)
    pane_checks=[]
    for i in range(3):
        pane=scene_dict(source_polarized=True)[f'light_filter{i}'];tr=pane['to_world']
        isolated=mi.load_dict(dict(type='scene',pane=pane));basis=[]
        for x,y in [(0,0),(.4,0),(0,.4)]:
            point=np.array(tr@mi.ScalarPoint3f(x,y,0));normal=np.array(tr@mi.ScalarVector3f(0,0,1));normal/=np.linalg.norm(normal)
            hit=isolated.ray_intersect(mi.Ray3f(mi.Point3f(point+normal*.0001),mi.Vector3f(-normal)))
            assert bool(hit.is_valid()[0]);basis.append(np.array(hit.sh_frame.s).reshape(3))
        dots=[float(np.dot(basis[0],v)) for v in basis[1:]];assert min(dots)>.99999
        pane_checks.append(dict(source=i,tangent_dots=dots))
    visibility=[]
    for frame in [0,24,47]:
        state,_=truth(frame);c=np.array([state[f'camera_{a}_m'] for a in 'xyz']);axis=c/np.linalg.norm(c)
        u=np.cross(axis,[0,1,0]);u/=np.linalg.norm(u);v=np.cross(axis,u);angle=np.arcsin(.02/np.linalg.norm(c))*.998
        angles=np.arange(128)*2*np.pi/128
        rays=axis*np.cos(angle)+(np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*v)*np.sin(angle)
        world_rays=rays@CV_ROTATION
        visible_scene=mi.load_dict(scene_dict(frame=frame));ball=next(s for s in visible_scene.shapes() if s.id()=='ball')
        hit=visible_scene.ray_intersect(mi.Ray3f(mi.Point3f(ORIGIN),mi.Vector3f(world_rays.T)))
        visible=float(np.mean(np.array(hit.shape==mi.ShapePtr(ball))));assert visible==1.
        visibility.append(dict(frame=frame,silhouette_adjacent_visible_fraction=visible))
    small=mi.load_dict(scene_dict(width=160,height=120));image=render_stokes(small,16,258)
    np.savez_compressed(a.output/'smoke-stokes.npz',stokes=image)
    result=dict(status='PASS',mitsuba=mi.__version__,variant=mi.variant(),malus=values,camera=check,
        fixed_pane_axes=pane_checks,visibility=visibility,smoke_shape=list(image.shape),qualification='Ideal achromatic filters and placeholder iron/pplastic; not actual CPL, steel or CMOS calibration')
    (a.output/'checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
