"""3 chute reflectances x 3 same-side light layouts x 3 positions. No polarization model."""
import argparse
import json
from pathlib import Path
import sys
import bpy
from mathutils import Vector


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=128);p.add_argument('--device',choices=['CPU','OPTIX'],default='OPTIX')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);base=a.base.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.samples<1:raise ValueError('samples must be positive')
    truth=json.loads((base/'truth.json').read_text());records=[];done=0
    poses=[0,24,47];colors={'dark':.02,'mid':.11,'light':.65}
    for color,albedo in colors.items():
        for layout in ['soft_front','small_front','soft_side']:
            (out/'progress.json').write_text(json.dumps(dict(status='rendering',case=color+'-'+layout,completed=done,total=27)))
            bpy.ops.wm.open_mainfile(filepath=str(base/'scene.blend'),load_ui=False);scene=bpy.context.scene
            scene.render.threads_mode='FIXED';scene.render.threads=2;scene.cycles.samples=a.samples
            scene.cycles.use_denoising=False;scene.cycles.use_adaptive_sampling=False;scene.cycles.seed=258
            if a.device=='OPTIX':
                prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='OPTIX';prefs.refresh_devices()
                found=False
                for device in prefs.devices:device.use=device.type=='OPTIX';found=found or device.use
                if not found:raise RuntimeError('No OptiX device available')
                scene.cycles.device='GPU'
            else:scene.cycles.device='CPU'
            node=bpy.data.objects['OpaqueFloor'].data.materials[0].node_tree.nodes.get('Principled BSDF')
            node.inputs['Base Color'].default_value=(albedo,albedo,albedo,1)
            lights=[bpy.data.objects[n] for n in ['LeftSoftbox','RightSoftbox','UpperFill']]
            if layout=='small_front':
                for light in lights:light.data.size=.02
            elif layout=='soft_side':
                for light,location in zip(lights,[(-.18,-.015,.40),(.18,-.015,.40),(0,-.12,.56)]):
                    light.location=location;light.rotation_euler=(Vector((0,0,.30))-light.location).to_track_quat('-Z','Y').to_euler();light.data.size=.16
            case=out/(color+'-'+layout);case.mkdir(exist_ok=True);scene.frame_set(1)
            bpy.ops.wm.save_as_mainfile(filepath=str(case/'scene.blend'))
            settings=dict(chute_linear_base_color=albedo,layout=layout,samples=a.samples,device=a.device,polarization=False,
                light_parameters=[dict(name=o.name,power_W=o.data.energy,size_m=o.data.size,position=list(o.location)) for o in lights])
            (case/'settings.json').write_text(json.dumps(settings,indent=2))
            for source_index in poses:
                target=case/f'pose-{source_index:03}';(target/'frames').mkdir(parents=True,exist_ok=True);(target/'linear').mkdir(exist_ok=True)
                (target/'progress.json').write_text(json.dumps(dict(status='rendering',completed=0,total=1)))
                scene.frame_set(source_index+1);scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_depth='8'
                scene.render.filepath=str(target/'frames/000000.png');bpy.ops.render.render(write_still=True)
                scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_depth='32'
                bpy.data.images['Render Result'].save_render(str(target/'linear/000000.exr'),scene=scene)
                for name in ['profile.json','camera-check.json','timing.json']:(target/name).write_bytes((base/name).read_bytes())
                row=truth[source_index].copy();row.update(frame=0,time_s=0,source_frame=source_index,source_time_s=source_index/30)
                (target/'truth.json').write_text(json.dumps([row],indent=2))
                (target/'timestamps.csv').write_text('frame_index,frame_id,timestamp_ticks\n0,100,18000000000000000000\n')
                meta=json.loads((base/'manifest.json').read_text());meta.update(frames=1,samples=a.samples,device=a.device,
                    matrix=settings,source_frame=source_index,qualification='Sparse known-seed image-formation probe, not temporal tracking or sensor calibration')
                (target/'manifest.json').write_text(json.dumps(meta,indent=2));(target/'progress.json').write_text(json.dumps(dict(status='finished',completed=1,total=1)))
                records.append(dict(case=case.name,pose=source_index,fixture=str(target.relative_to(out))));done+=1
                (out/'progress.json').write_text(json.dumps(dict(status='rendering',case=case.name,completed=done,total=27)))
                print('AIM_MATRIX',done,27,case.name,source_index,flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(synthetic_only=True,description='Fixed light powers, varied surface color/emitter size/placement; not equal measured irradiance',
        polarization_simulated=False,cases=records),indent=2))
    (out/'progress.json').write_text(json.dumps(dict(status='finished',completed=done,total=27)))


if __name__=='__main__':main()
