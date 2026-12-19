"""Run with Blender's Python: parametric opaque chute, same-side lights, sphere and analytic truth."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix,Vector

W,H,FPS=800,600,30
CV_FROM_CAMERA=Matrix(((1,0,0),(0,-1,0),(0,0,-1)))


def material(name,color,metallic=0.,roughness=.5):
    m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes.get('Principled BSDF')
    n.inputs['Base Color'].default_value=(*color,1);n.inputs['Metallic'].default_value=metallic;n.inputs['Roughness'].default_value=roughness
    return m


def box(name,location,dimensions,mat,parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,0));o=bpy.context.object;o.name=name
    o.parent=parent;o.location=location;o.dimensions=dimensions;o.data.materials.append(mat)
    return o


def intrinsics(scene,camera):
    p=camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=W,y=H,scale_x=1.,scale_y=1.)
    # Projection is in edge-origin coordinates; OpenCV integer coordinates index pixel centers.
    return [[p[0][0]*W/2,0,(1-p[0][2])*W/2-.5],
            [0,p[1][1]*H/2,(1+p[1][2])*H/2-.5],[0,0,1]]


def configure_camera(scene):
    data=bpy.data.cameras.new('AIMCamera');camera=bpy.data.objects.new('AIMCamera',data);scene.collection.objects.link(camera)
    camera.location=(0,-.12,.6);camera.rotation_euler=(Vector((0,0,.30))-camera.location).to_track_quat('-Z','Y').to_euler()
    data.type='PERSP';data.lens=4.6;data.sensor_fit='HORIZONTAL';data.sensor_width=4.6*W/(500/math.tan(math.radians(30)))
    data.dof.use_dof=False;data.clip_start=.005;data.clip_end=10;scene.camera=camera;bpy.context.view_layer.update()
    # Solve actual Blender projection shifts rather than assuming their sign/aspect convention.
    base=intrinsics(scene,camera);epsilon=1e-3
    data.shift_x=epsilon;kx=intrinsics(scene,camera);data.shift_x=0
    data.shift_y=epsilon;ky=intrinsics(scene,camera);data.shift_y=0
    data.shift_x=(400-base[0][2])/((kx[0][2]-base[0][2])/epsilon)
    data.shift_y=(300-base[1][2])/((ky[1][2]-base[1][2])/epsilon)
    return camera,intrinsics(scene,camera)


def light(name,location,power,size,target):
    data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=size
    o=bpy.data.objects.new(name,data);bpy.context.scene.collection.objects.link(o);o.location=location
    o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()


def cv_transform(camera):return CV_FROM_CAMERA@camera.matrix_world.to_3x3().transposed()


def camera_point(camera,world):return cv_transform(camera)@(world-camera.location)


def truth_state(camera,track,t):
    s=.055*math.sin(1.5*t-.6);v=.0825*math.cos(1.5*t-.6);a=-.12375*math.sin(1.5*t-.6)
    local=Vector((s,0,.02));world=track.matrix_world@local
    rotation=cv_transform(camera)@track.matrix_world.to_3x3()
    return camera_point(camera,world),rotation@Vector((v,0,0)),rotation@Vector((a,0,0))


def visibility(scene,camera,sphere,c):
    axis=c.normalized();e1=axis.cross(Vector((0,1,0))).normalized();e2=axis.cross(e1)
    angle=math.asin(.02/c.length)*.998;inverse=cv_transform(camera).transposed();hits=0
    deps=bpy.context.evaluated_depsgraph_get()
    for i in range(128):
        a=2*math.pi*i/128;ray=axis*math.cos(angle)+(e1*math.cos(a)+e2*math.sin(a))*math.sin(angle)
        hit,_,_,_,obj,_=scene.ray_cast(deps,camera.location,inverse@ray,distance=2)
        hits+=bool(hit and obj.original==sphere)
    return hits/128


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--frames',type=int,default=48)
    p.add_argument('--samples',type=int,default=64);p.add_argument('--pitch-deg',type=float,default=12)
    p.add_argument('--material',choices=['steel','diffuse'],default='steel');p.add_argument('--wall-height',type=float,default=.025)
    p.add_argument('--exposure-ms',type=float,default=0)
    p.add_argument('--light-scale',type=float,default=.03)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:]);out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.frames<1 or args.samples<1 or not 0<=args.exposure_ms<1000/FPS:raise ValueError('Invalid render settings')
    if not math.isfinite(args.light_scale) or args.light_scale<=0 or not math.isfinite(args.pitch_deg) or not math.isfinite(args.wall_height) or args.wall_height<0:raise ValueError('Invalid scene parameters')
    (out/'progress.json').write_text(json.dumps(dict(status='initializing',completed=0,total=args.frames)))
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=args.samples
    scene.cycles.use_denoising=False;scene.cycles.use_adaptive_sampling=False;scene.cycles.seed=258
    scene.cycles.max_bounces=6;scene.render.resolution_x=W;scene.render.resolution_y=H;scene.render.resolution_percentage=100
    scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1;scene.render.fps=FPS;scene.render.fps_base=1
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='8'
    scene.view_settings.view_transform='Standard';scene.view_settings.exposure=0;scene.view_settings.gamma=1
    scene.render.use_motion_blur=args.exposure_ms>0;scene.render.motion_blur_shutter=args.exposure_ms*.001*FPS
    scene.render.motion_blur_position='CENTER';scene.cycles.rolling_shutter_type='NONE'
    scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs['Color'].default_value=(.08,.08,.08,1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.12
    camera,k=configure_camera(scene)
    chute=material('MatteGrayChute',(.11,.11,.11),roughness=.8)
    ballmat=material('SyntheticSteel',(.62,.65,.69),metallic=1,roughness=.12) if args.material=='steel' else material('DiffuseControl',(.8,.8,.8),roughness=.6)
    track=bpy.data.objects.new('ChutePivot',None);scene.collection.objects.link(track);track.location=(0,0,.28);track.rotation_euler[1]=-math.radians(args.pitch_deg)
    box('OpaqueFloor',(0,0,-.002),(.24,.064,.004),chute,track)
    for sign in [-1,1]:box('SideWall'+str(sign),(0,sign*.029,args.wall_height/2),(.24,.006,args.wall_height),chute,track)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256,ring_count=128,radius=.02)
    sphere=bpy.context.object;sphere.name='Ball';sphere.parent=track;sphere.location=(0,0,.02);sphere.data.materials.append(ballmat)
    for polygon in sphere.data.polygons:polygon.use_smooth=True
    sphere.driver_add('location',0).driver.expression='.055*sin(1.5*(frame-1)/30-.6)'
    light('LeftSoftbox',(-.13,-.12,.53),8*args.light_scale,.16,(0,0,.30))
    light('RightSoftbox',(.14,-.10,.50),6*args.light_scale,.14,(0,0,.30))
    light('UpperFill',(0,.10,.55),4*args.light_scale,.18,(0,0,.30));bpy.context.view_layer.update()
    origin=camera_point(camera,Vector((0,0,0)));rotation=cv_transform(camera)
    profile=dict(format_version=1,profile_id='blender-placeholder-'+args.material,parameters_status='placeholder',synthetic_only=1,
        image_width=W,image_height=H,intrinsics_source='assumed_intrinsics',assumed_intrinsics=dict(fx_px=k[0][0],fy_px=k[1][1],cx_px=k[0][2],cy_px=k[1][2]),
        ball_diameter_m=.04,motion_constraint='camera_xyz',motion_plane=dict(origin_camera_m=list(origin),axis_x_camera=list(rotation@Vector((1,0,0))),axis_y_camera=list(rotation@Vector((0,0,1)))),
        jerk_psd_m2_s5=2.,edge_sigma_px=.6,minimum_arc_degrees=200.)
    (out/'profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    # Independent Blender projection utility versus the exported OpenCV K, across the field.
    errors=[]
    for x,y,z in [(-.08,-.05,.25),(.06,.04,.35),(.0,.0,.3),(.12,.06,.5)]:
        c=Vector((x,y,z));world=camera.matrix_world@(CV_FROM_CAMERA@c)
        q=world_to_camera_view(scene,camera,world)
        actual=Vector((q.x*W-.5,(1-q.y)*H-.5));expected=Vector((k[0][0]*x/z+k[0][2],k[1][1]*y/z+k[1][2]))
        errors.append((actual-expected).length)
    if max(errors)>.002:raise RuntimeError('Camera coordinate/projection check failed: '+str(errors))
    (out/'camera-check.json').write_text(json.dumps(dict(checks='PASS',projection_error_px=errors,
        pixel_convention='OpenCV integer pixel centers, Blender edge-origin projection minus 0.5',
        intrinsics=k,blender=bpy.app.version_string),indent=2))
    (out/'frames').mkdir(exist_ok=True);(out/'linear').mkdir(exist_ok=True)
    scene.frame_start=1;scene.frame_end=args.frames;scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'))
    rows=[]
    for i in range(args.frames):
        scene.frame_set(i+1);bpy.context.view_layer.update();c,v,a=truth_state(camera,track,i/FPS)
        measured=camera_point(camera,sphere.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation)
        if (c-measured).length>2e-6:raise RuntimeError('Analytic animation and evaluated scene disagree')
        fraction=visibility(scene,camera,sphere,c);nc,_,_=truth_state(camera,track,(i+1)/FPS)
        rows.append(dict(frame=i,time_s=i/FPS,visible=int(fraction>0),partial=int(fraction<.98),derivative_valid=1,
            silhouette_visible_fraction=fraction,
            **{f'camera_{axis}_m':c[j] for j,axis in enumerate('xyz')},
            **{f'camera_v{axis}_m_s':v[j] for j,axis in enumerate('xyz')},
            **{f'camera_a{axis}_m_s2':a[j] for j,axis in enumerate('xyz')},
            **{f'next_camera_{axis}_m':nc[j] for j,axis in enumerate('xyz')}))
        scene.render.filepath=str(out/'frames'/f'{i:06}.png');bpy.ops.render.render(write_still=True)
        scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_depth='32'
        bpy.data.images['Render Result'].save_render(str(out/'linear'/f'{i:06}.exr'),scene=scene)
        scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_depth='8'
        (out/'progress.json').write_text(json.dumps(dict(status='rendering',completed=i+1,total=args.frames)))
        print('AIM_RENDER',i+1,args.frames,flush=True)
    (out/'truth.json').write_text(json.dumps(rows,indent=2))
    with (out/'timestamps.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame_index','frame_id','timestamp_ticks'])
        for i in range(args.frames):w.writerow([i,i+100,18000000000000000000+i*3000])
    (out/'timing.json').write_text(json.dumps(dict(format_version=1,profile_id='blender-synthetic-uniform',tick_hz=90000,nominal_fps=30,
        event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1),indent=2))
    (out/'manifest.json').write_text(json.dumps(dict(synthetic_only=True,placeholder_geometry=True,blender_version=bpy.app.version_string,
        device='CPU',frames=args.frames,samples=args.samples,denoising=False,material=args.material,pitch_deg=args.pitch_deg,
        wall_height_m=args.wall_height,exposure_ms=args.exposure_ms,rolling_shutter=False,light_power_scale=args.light_scale,
        lighting='Three same-side area lights; arbitrary power, not measured irradiance',
        visibility='128 silhouette-adjacent geometric rays; does not measure photometric edge contrast',
        sensor_model='None: Cycles sampling noise is not OV2640 noise; PNG is Standard/sRGB preview, EXR is scene-linear',
        physics='Prescribed analytic motion along a fixed-pitch opaque chute; not a validated ball/chute dynamics model'),indent=2))
    (out/'progress.json').write_text(json.dumps(dict(status='finished',completed=args.frames,total=args.frames)))


if __name__=='__main__':main()
