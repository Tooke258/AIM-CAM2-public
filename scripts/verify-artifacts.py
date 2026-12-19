"""Verify external baseline recordings/cache and the committed scale model."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts-root',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];manifest=json.loads((root/'provenance/artifacts.json').read_text(encoding='utf-8'))
    for group,base in [('external_inputs',a.artifacts_root),('committed_inputs',root)]:
        for entry in manifest[group]:
            path=base/entry['path']
            if not path.is_file():raise SystemExit('Missing baseline input: '+str(path))
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise SystemExit('SHA256 mismatch: '+str(path))
            print('OK',entry['path'])


if __name__=='__main__':main()
