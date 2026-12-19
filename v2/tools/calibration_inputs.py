"""Shared scene exclusions for fitting and frozen-model calibration diagnostics."""
import json
from pathlib import Path


def reject_invalid_scene(capture):
    root=Path(capture)
    for name in ['scene-validation.json','session.json']:
        path=root/name
        if not path.exists():continue
        value=json.loads(path.read_text(encoding='utf-8'))
        if value.get('usable_for_camera_calibration') is False or value.get('usable_for_accuracy_or_repeatability') is False:
            raise ValueError('Capture explicitly excluded by scene validation')
