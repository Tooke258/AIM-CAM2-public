"""Independent App identity using the existing tracking touchscreen shell."""
from pathlib import Path
import importlib.util
import sys

ROOT=Path(__file__).resolve().parent
APP_ID='aim_glint_parallel'


def configure_shell(root=ROOT):
    root=Path(root)
    shell_path=root/'glint_app_shell.py'
    if not shell_path.is_file():shell_path=root.parent/'maixcam2_glint_app/main.py'
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    if not (root/'glint_panel.py').exists():
        sys.path.insert(0,str(root.parent/'maixcam2_glint_app'))
    spec=importlib.util.spec_from_file_location('aim_parallel_shell',shell_path)
    shell=importlib.util.module_from_spec(spec);spec.loader.exec_module(shell)
    shell.APP_ID=APP_ID;shell.ROOT=root
    shell.DEFAULT_ROI=(300,500,1450,160)
    shell.PIPELINE_MODULE='parallel_glint_app_baseline'
    shell.COMMON_CAPTURE_LOCK=Path('/maixapp/share/aim_glint_30/.capture.lock')
    import glint_panel_view
    glint_panel_view.APP_TITLE='AIM  PARALLEL GLINT'
    glint_panel_view.APP_SUBTITLE='v0.3.2 | native60 | ISP 1x | CPU1 TX'
    glint_panel_view.CPU_PRIORITY_LABEL='CPU0/1: -10 (baseline)'
    glint_panel_view.EXPOSURE_BASELINE_LABEL='2500 us (base)'
    glint_panel_view.GAIN_LABEL='A/D/ISP target 1x'
    import glint_settings
    glint_settings.DEFAULTS['producer_nice']=-10
    glint_settings.DEFAULTS.update(roi_x=300,roi_y=500,roi_w=1450,roi_h=160)
    import glint_panel
    glint_panel.DEFAULT_ROI=shell.DEFAULT_ROI
    return shell


def main(argv=None):
    configure_shell().main(argv)


if __name__=='__main__':main()
