"""Prepare a standalone material recorder for official maixtool release."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil


def prepare(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    v2 = Path(__file__).resolve().parents[1]
    sources = [v2/'maixcam2_capture_app'/name for name in
               ('main.py', 'capture_core.py', 'capture_camera.py', 'capture_ui.py', 'app.yaml')]
    sources += [v2/'maixcam2_viewfinder_app'/name for name in ('preview_core.py', 'preview_ui.py')]
    sources += [v2/'maixcam2_glint_app'/name for name in ('glint_settings.py', 'glint_panel_view.py')]
    sources += [v2/'tools'/name for name in ('roi_geometry.py', 'camera_controls.py', 'camera_light.py', 'borrowed_nv21.py', 'preview_geometry.py')]
    for source in sources:
        shutil.copy2(source, destination/source.name)
    import cv2
    import numpy as np
    icon = np.full((96, 96, 3), (37, 25, 17), np.uint8)
    cv2.rectangle(icon, (9, 18), (86, 77), (173, 235, 100), 3)
    cv2.circle(icon, (48, 47), 20, (110, 125, 250), -1)
    cv2.rectangle(icon, (32, 80), (64, 85), (248, 240, 232), -1)
    (destination/'assets').mkdir()
    if not cv2.imwrite(str(destination/'assets/icon.png'), icon):
        raise OSError('Could not write App icon')
    files = {}
    for path in sorted(destination.rglob('*')):
        if path.is_file():
            if path.suffix == '.py':
                ast.parse(path.read_text(encoding='utf-8'))
            files[path.relative_to(destination).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (destination/'manifest.json').write_text(json.dumps(dict(app_id='aim_material_capture', files=files), indent=2)+'\n', encoding='utf-8')
    return dict(output=str(destination), files=len(files), models_included=False, tracking_settings_written=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(prepare(parser.parse_args().output)))
