"""Build a small standalone viewfinder tree for official maixtool packaging."""
import argparse,ast,hashlib,json,shutil
from pathlib import Path

def prepare(destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    v2=Path(__file__).resolve().parents[1]
    sources=[v2/'maixcam2_viewfinder_app'/name for name in ['main.py','preview_core.py','preview_ui.py','app.yaml']]
    sources += [v2/'maixcam2_glint_app'/name for name in ['glint_settings.py','glint_panel_view.py']]
    sources += [v2/'tools'/name for name in ['roi_geometry.py','camera_light.py','camera_controls.py']]
    for source in sources:shutil.copy2(source,destination/source.name)
    import cv2,numpy as np
    icon=np.full((96,96,3),(37,25,17),np.uint8)
    cv2.rectangle(icon,(9,17),(86,77),(173,235,100),3)
    cv2.circle(icon,(48,47),21,(248,240,232),3)
    cv2.line(icon,(48,18),(48,32),(173,235,100),2);cv2.line(icon,(48,62),(48,77),(173,235,100),2)
    cv2.line(icon,(19,47),(33,47),(173,235,100),2);cv2.line(icon,(63,47),(78,47),(173,235,100),2)
    (destination/'assets').mkdir();cv2.imwrite(str(destination/'assets/icon.png'),icon)
    files={}
    for path in sorted(destination.rglob('*')):
        if not path.is_file():continue
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'))
        files[path.relative_to(destination).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    (destination/'manifest.json').write_text(json.dumps(dict(app_id='aim_viewfinder',files=files),indent=2)+'\n',encoding='utf-8')
    return dict(output=str(destination),files=len(files),models_included=False,shared_settings='/maixapp/share/aim_glint_30/settings.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    print(json.dumps(prepare(p.parse_args().output)))
