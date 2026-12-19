"""Prepare a self-contained App directory for official maixtool release."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

PINS = {
    'models/yolo26-one2many.axmodel': '5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c',
    'lib/libaim_white_glint.so': '49cb02f85ede85bf033d83873a0046f33ec1b30695ede809b78ea3913d6b9ed4',
    # v0.5.3 candidate: additive 1920x260 fast path, original 1300 path retained.
    'lib/libaim_nv21_front.so': '1ba777eb17c0299233323c8dfc590a32327f3cdae8e375e26fc02337cfe68f62',
}


def dependency_files(tools, entry='live_glint_pipeline'):
    pending, found = [entry], set()
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = tools/(name+'.py')
        if not path.is_file():
            continue
        found.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                pending.extend(x.name.split('.')[0] for x in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                pending.append(node.module.split('.')[0])
    return [tools/(name+'.py') for name in sorted(found)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--glint-library', type=Path, required=True)
    p.add_argument('--front-library', type=Path, required=True)
    a = p.parse_args()
    sha = lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
    assets = dict(zip(PINS, [a.model, a.glint_library, a.front_library]))
    for name, source in assets.items():
        if sha(source) != PINS[name]:
            raise RuntimeError('Baseline binary hash mismatch: '+name)
    a.output.mkdir(parents=True, exist_ok=False)
    v2 = Path(__file__).resolve().parents[1]
    for name in ['main.py', 'app.yaml','glint_settings.py','glint_panel_view.py','glint_panel.py']:
        shutil.copy2(v2/'maixcam2_glint_app'/name, a.output/name)
    (a.output/'assets').mkdir()
    shutil.copy2(v2/'maixcam2_app/assets/icon.png', a.output/'assets/icon.png')
    (a.output/'runtime').mkdir()
    for source in dependency_files(v2/'tools'):
        shutil.copy2(source, a.output/'runtime'/source.name)
    for name, source in assets.items():
        path = a.output/name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, path)
    files = {p.relative_to(a.output).as_posix(): sha(p) for p in sorted(a.output.rglob('*')) if p.is_file()}
    (a.output/'manifest.json').write_text(json.dumps(dict(app_id='aim_glint_30', files=files),indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output), files=len(files)),ensure_ascii=False))


if __name__ == '__main__':
    main()
