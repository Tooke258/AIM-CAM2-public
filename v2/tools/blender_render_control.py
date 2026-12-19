"""Sparse controlled renders from a saved fixture; shadow-ray override is deliberately nonphysical."""
import argparse
import json
from pathlib import Path
import sys
import bpy


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--material',choices=['steel','diffuse'],default='steel');p.add_argument('--samples',type=int,default=128)
    p.add_argument('--shadow',choices=['on','off'],default='on')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);base=a.base.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.samples<1:raise ValueError('samples must be positive')
    (out/'progress.json').write_text(json.dumps(dict(status='rendering',completed=0,total=1)))
    bpy.ops.wm.open_mainfile(filepath=str(base/'scene.blend'),load_ui=False)
    scene=bpy.context.scene;scene.cycles.device='CPU';scene.render.threads_mode='FIXED';scene.render.threads=2
    scene.cycles.samples=a.samples;scene.cycles.use_denoising=False;scene.cycles.use_adaptive_sampling=False;scene.cycles.seed=258
    ball=bpy.data.objects['Ball'];ball.visible_shadow=a.shadow=='on'
    node=ball.data.materials[0].node_tree.nodes.get('Principled BSDF')
    if a.material=='diffuse':
        node.inputs['Metallic'].default_value=0;node.inputs['Roughness'].default_value=.6;node.inputs['Base Color'].default_value=(.8,.8,.8,1)
    scene.frame_set(1);(out/'frames').mkdir(exist_ok=True);(out/'linear').mkdir(exist_ok=True)
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_depth='8';scene.render.filepath=str(out/'frames/000000.png')
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'));bpy.ops.render.render(write_still=True)
    scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_depth='32'
    bpy.data.images['Render Result'].save_render(str(out/'linear/000000.exr'),scene=scene)
    for name in ['profile.json','camera-check.json']:(out/name).write_bytes((base/name).read_bytes())
    truth=json.loads((base/'truth.json').read_text());(out/'truth.json').write_text(json.dumps(truth[:1],indent=2))
    (out/'timestamps.csv').write_text('frame_index,frame_id,timestamp_ticks\n0,100,18000000000000000000\n')
    (out/'timing.json').write_bytes((base/'timing.json').read_bytes())
    meta=json.loads((base/'manifest.json').read_text());meta.update(frames=1,samples=a.samples,material=a.material,
        control_ball_shadow_rays_visible=ball.visible_shadow,qualification='Sparse first-frame diagnostic; shadow-ray-off is nonphysical, not a lighting solution')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2));(out/'progress.json').write_text(json.dumps(dict(status='finished',completed=1,total=1)))


if __name__=='__main__':main()
