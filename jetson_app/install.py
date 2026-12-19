"""Create user desktop/service launchers on Jetson; does not start the app."""
import argparse
import json
from pathlib import Path
import shlex
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if sys.version_info < (3,10):raise SystemExit('Python >= 3.10 required')
    root=Path(__file__).resolve().parent;home=Path.home()
    wrapper=home/'.local/bin/aim-jetson'
    script='#!/bin/sh\nexec '+shlex.quote(sys.executable)+' '+shlex.quote(str(root/'app.py'))+' --config '+shlex.quote(str(root/'settings.json'))+' "$@"\n'
    quote=lambda s:'"'+str(s).replace('\\','\\\\').replace('"','\\"').replace('`','\\`').replace('$','\\$')+'"'
    desktop='\n'.join(['[Desktop Entry]','Type=Application','Name=AIM Jetson 接收与解算',
        'Comment=CAM2 USB receiver and constrained position solver', 'Exec='+quote(wrapper),
        'Icon='+str(root/'static/icon.svg'),'Terminal=false','Categories=Science;Engineering;',''])
    unit='\n'.join(['[Unit]','Description=AIM Jetson USB receiver and geometry service',
        'After=network.target','','[Service]','Type=simple',
        'ExecStart='+json.dumps(str(wrapper))+' --no-browser','Restart=on-failure','RestartSec=3',
        'TimeoutStopSec=15','KillSignal=SIGTERM','','[Install]','WantedBy=default.target',''])
    files={wrapper:script,home/'.local/share/applications/aim-jetson.desktop':desktop,
           home/'.config/systemd/user/aim-jetson.service':unit}
    if a.dry_run:
        print(json.dumps({str(k):v for k,v in files.items()},ensure_ascii=False,indent=2));return
    if sys.platform!='linux':raise SystemExit('Install on Linux; use --dry-run to inspect on PC')
    for path,content in files.items():
        if path.exists():raise SystemExit('Existing launcher: '+str(path)+'; inspect before replacing')
    for path,content in files.items():
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding='utf-8')
    wrapper.chmod(0o755)
    print('Installed desktop entry and user unit. Nothing started or enabled.')
    print('Optional headless service: systemctl --user daemon-reload && systemctl --user enable --now aim-jetson.service')


if __name__=='__main__':main()
