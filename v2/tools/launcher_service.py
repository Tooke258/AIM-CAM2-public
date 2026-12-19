"""Reversibly stop only the systemd launcher service during a benchmark."""
import subprocess


class LauncherServiceScope:
    unit = 'launcher.service'

    def __init__(self, run=None):
        self.run = run or subprocess.run
        self.info = None

    def command(self, *args):
        return self.run(['systemctl', *args, self.unit], check=True,
                        capture_output=True, text=True, timeout=20).stdout

    def state(self):
        raw = self.command('show', '--property=ActiveState,SubState,MainPID,KillMode,Restart')
        return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)

    def start(self):
        before = self.state()
        if before.get('ActiveState') != 'active' or before.get('KillMode') != 'control-group':
            raise RuntimeError(('Expected active launcher with control-group cleanup', before))
        self.info = dict(unit=self.unit, before=before, restored=False)
        try:
            self.command('stop')
            self.info['during'] = self.state()
            if self.info['during'].get('ActiveState') != 'inactive':
                raise RuntimeError(('Launcher did not stop', self.info['during']))
        except BaseException:
            self.finish()
            raise
        return self.info

    def finish(self):
        if self.info is None or self.info['restored']:
            return self.info
        self.command('start')
        self.info['after'] = self.state()
        self.info['restored'] = self.info['after'].get('ActiveState') == 'active'
        if not self.info['restored']:
            raise RuntimeError(('Launcher restoration failed', self.info))
        return self.info
