"""Package the independent App; copy shared UI without forking its source."""
import argparse,hashlib,json,shutil
from pathlib import Path
from prepare_glint_app import dependency_files

PINS={
    'models/yolo26-one2many.axmodel':'6e70ff71c043817bff9637823d4fb0e6ed57550bb0c719168fd2d594c442d2be',
    'lib/libaim_white_glint.so':'49cb02f85ede85bf033d83873a0046f33ec1b30695ede809b78ea3913d6b9ed4',
    'lib/libaim_nv21_front.so':'7b5106b55f183285f129a41363b0d791fcabba269d30a39720e1329d80ed80a5',
    'lib/libaim_direct_white.so':'eedd354e4c2d941ddd1fbf88a77464b5e73d9eb5243e8e9020b524870ea24f43',
}
GAIN_PIN='7f54a2a908a3f8e5ffd086fb9502ad365f856da3f4a0a55cd51576ef07a1a982'


def prepare(output,model,glint_library,front_library,component_library,profile=None,gain_library=None):
    output=Path(output);v2=Path(__file__).resolve().parents[1]
    assets=dict(zip(PINS,map(Path,(model,glint_library,front_library,component_library))))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for name,source in assets.items():
        if sha(source)!=PINS[name]:raise ValueError('Pinned binary mismatch: '+name)
    profile=Path(profile) if profile is not None else v2/'configs/cam2-native60-lowisp1x-20261206.json'
    profile_data=json.loads(profile.read_text(encoding='utf-8'))
    if profile_data['capture'].get('isp_gain_request') is not None:
        if gain_library is None or sha(Path(gain_library))!=GAIN_PIN:raise ValueError('Pinned ISP gain library required')
        assets['lib/libaim_camera_gain.so']=Path(gain_library)
    output.mkdir(parents=True,exist_ok=False)
    for name in ('main.py','app.yaml'):shutil.copy2(v2/'maixcam2_parallel_glint_app'/name,output/name)
    shutil.copy2(v2/'maixcam2_glint_app/main.py',output/'glint_app_shell.py')
    for name in ('glint_settings.py','glint_panel_view.py','glint_panel.py'):
        shutil.copy2(v2/'maixcam2_glint_app'/name,output/name)
    (output/'assets').mkdir();shutil.copy2(v2/'maixcam2_app/assets/icon.png',output/'assets/icon.png')
    (output/'runtime').mkdir()
    runtime_files=set(dependency_files(v2/'tools',entry='parallel_glint_app_baseline'))
    runtime_files.update(dependency_files(v2/'tools',entry='preview_geometry'))
    for source in sorted(runtime_files):
        shutil.copy2(source,output/'runtime'/source.name)
    for name in ('capture_core.py','capture_camera.py'):
        shutil.copy2(v2/'maixcam2_capture_app'/name,output/'runtime'/name)
    if profile_data['capture']['source_fps']!=60:raise ValueError('Current package selects native60; use frozen v0.2.1 for native30 rollback')
    shutil.copy2(profile,output/'runtime/baseline-profile.json')
    for name,source in assets.items():
        dest=output/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    files={p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    version=next(line.split(':',1)[1].strip() for line in (output/'app.yaml').read_text(encoding='utf-8').splitlines() if line.startswith('version:'))
    manifest=dict(app_id='aim_glint_parallel',version=version,files=files,
        baseline_id=profile_data['id'],
        runtime_contract='native60 CaptureCamera, ISP1x verified and restored, low-gain mean-excess9, baseline2500us or explicit exposure, CPU1 sender, CPU0 NPU, formal-frame tracking counts; dynamic qualification pending')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return dict(output=str(output),files=len(files),app_id=manifest['app_id'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output','model','glint-library','front-library','component-library'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gain-library',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.output,a.model,a.glint_library,a.front_library,a.component_library,gain_library=a.gain_library)))


if __name__=='__main__':main()
