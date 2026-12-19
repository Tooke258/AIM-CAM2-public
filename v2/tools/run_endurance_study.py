"""Bounded local batch study. No LLM/network; checkpointed trials plus one-process soak."""
import argparse
import copy
import csv
from datetime import datetime,timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import imageio_ffmpeg as ff

from benchmark_sphere import evaluate
from make_sphere_fixtures import focal_from_fov,trajectory


def atomic(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(path)


def timestamp():return datetime.now(timezone.utc).isoformat()


def process_alive(pid):
    if os.name=='nt':
        r=subprocess.run(['tasklist','/FI',f'PID eq {pid}','/FO','CSV','/NH'],capture_output=True,text=True,errors='replace',timeout=5)
        return any(len(row)>1 and row[1]==str(pid) for row in csv.reader(r.stdout.splitlines()))
    try:os.kill(pid,0);return True
    except OSError:return False


class Study:
    def __init__(self,args):
        self.args=args;self.root=Path(__file__).resolve().parents[1];self.out=args.output.resolve();self.out.mkdir(parents=True,exist_ok=True)
        self.exe=self.root/'build/Release/ball_tracker_sphere.exe'
        if not self.exe.exists():raise RuntimeError('Build the sphere target first')
        self.env=os.environ.copy();dirs=sorted({str(p.parent) for p in args.opencv.rglob('*.dll')})
        if os.name=='nt' and not dirs:raise RuntimeError('CUDA OpenCV DLLs unavailable')
        self.env['PATH']=os.pathsep.join(dirs)+os.pathsep+self.env['PATH']
        self.started=time.monotonic();self.deadline=self.started+args.minutes*60
        self.records=[];self.completed=set();self.phase='starting';self.current=None;self.rng=random.Random(73193)
        self.lock=self.out/'worker.lock';self.stop=self.out/'STOP';self.results=self.out/'results.jsonl'
        signature_files=[self.exe,Path(__file__),self.root/'tools/benchmark_sphere.py',
                         self.root/'tools/evaluate_tracking.py',self.root/'tools/make_sphere_fixtures.py']
        signature=hashlib.sha256(b''.join(path.read_bytes() for path in signature_files)).hexdigest()
        manifest=self.out/'study.json'
        if self.lock.exists():
            previous=json.loads(self.lock.read_text())
            if process_alive(previous['pid']):raise RuntimeError(f'Worker already active: {previous["pid"]}')
            self.lock.unlink()
        if manifest.exists():
            old=json.loads(manifest.read_text())
            if not args.resume:raise RuntimeError('Output already has a study; pass --resume or choose a new output')
            if old['signature']!=signature:raise RuntimeError('Executable/driver changed; choose a new output to avoid mixed measurements')
            if self.stop.exists():self.stop.unlink()
            if self.results.exists():
                for line in self.results.read_text().splitlines():
                    try:row=json.loads(line)
                    except json.JSONDecodeError:continue
                    self.records.append(row);self.completed.add(row['id'])
        else:
            atomic(manifest,dict(signature=signature,created_utc=timestamp(),synthetic_only=True,no_llm_calls=True,
                  no_network_calls=True,fov_assumption='60 degree diagonal, 800x600 square pixels; not calibrated',
                  ffmpeg_effects='illustrative sensor noise/defocus/vignetting; not calibrated lens/sensor models',
                  memory_scope='native working set; GPU query is whole-device, not per-process',
                  ranking_scope='compare common completed scenarios only; no automatic parameter changes'))
        with self.lock.open('x') as f:json.dump(dict(pid=os.getpid(),started_utc=timestamp()),f)
        self.update('running')

    def update(self,status):
        atomic(self.out/'progress.json',dict(status=status,pid=os.getpid(),phase=self.phase,current=self.current,
             completed_trials=len(self.records),failed_trials=sum(r['status']!='ok' for r in self.records),
             elapsed_this_run_s=round(time.monotonic()-self.started,1),
             remaining_budget_s=round(max(0,self.deadline-time.monotonic()),1),updated_utc=timestamp()))

    def interrupted(self):return self.stop.exists() or time.monotonic()>=self.deadline

    def child(self,command,log,seconds,graceful_stop=None,telemetry=False):
        log.parent.mkdir(parents=True,exist_ok=True)
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        with log.open('w',encoding='utf-8') as stream:
            p=subprocess.Popen([str(c) for c in command],env=self.env,stdout=stream,stderr=subprocess.STDOUT,creationflags=flags)
            begin=time.monotonic();next_sample=begin+5;asked=None
            try:
                while p.poll() is None:
                    now=time.monotonic()
                    if telemetry and now>=next_sample:self.telemetry(p.pid);next_sample=now+10
                    if self.interrupted() or now-begin>=seconds:
                        if graceful_stop and asked is None:graceful_stop.touch();asked=now
                        if not graceful_stop or (asked is not None and now-asked>8):
                            p.terminate();p.wait(timeout=5);return -999
                    time.sleep(.2)
                return p.returncode
            finally:
                if p.poll() is None:p.kill();p.wait()

    def telemetry(self,pid):
        working=None
        if os.name=='nt':
            try:
                r=subprocess.run(['tasklist','/FI',f'PID eq {pid}','/FO','CSV','/NH'],capture_output=True,text=True,errors='replace',timeout=4)
                for row in csv.reader(r.stdout.splitlines()):
                    if len(row)>4 and row[1]==str(pid):working=int(''.join(c for c in row[4] if c.isdigit()))*1024
            except (OSError,ValueError,subprocess.TimeoutExpired):pass
        try:
            gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4).stdout.strip()
        except (OSError,subprocess.TimeoutExpired):gpu='unavailable'
        with (self.out/'telemetry.jsonl').open('a') as f:f.write(json.dumps(dict(utc=timestamp(),native_pid=pid,working_set_bytes=working,gpu_device_query=gpu))+'\n')

    def prepare(self):
        self.phase='prepare-diagonal-fov-fixtures';self.current=None;self.update('running')
        fixtures=self.out/'fixtures'
        if not (fixtures/'manifest.json').exists():
            code=self.child([sys.executable,self.root/'tools/make_sphere_fixtures.py','--output',fixtures,
                            '--fov-axis','diagonal','--include-reversal'],self.out/'logs/prepare.log',300)
            if code:raise RuntimeError('Fixture preparation failed; see logs/prepare.log')
        manifest=json.loads((fixtures/'manifest.json').read_text())
        if manifest.get('fov_assumption_axis')!='diagonal':raise RuntimeError('Study needs diagonal-FOV fixtures')
        fingerprint={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fixtures.iterdir() if p.is_file()}
        saved=self.out/'fixture-fingerprint.json'
        if saved.exists() and json.loads(saved.read_text())!=fingerprint:raise RuntimeError('Fixture contents changed; choose a new study output')
        if not saved.exists():atomic(saved,fingerprint)
        self.fixtures=fixtures;self.cases={c['name']:c for c in manifest['cases']}

    def trial(self,identifier,group,case_name,modify=lambda p:None,video=None,parameters=None):
        if identifier in self.completed:return
        if self.interrupted():return
        if shutil.disk_usage(self.out).free<2*1024**3:raise RuntimeError('Less than 2 GiB free; stopping before new trials')
        self.phase=group;self.current=identifier;self.update('running')
        case=self.cases[case_name];target=self.out/'trials'/identifier;target.mkdir(parents=True,exist_ok=True)
        profile=json.loads((self.fixtures/case['profile']).read_text());modify(profile)
        selected=target/'profile.json';atomic(selected,profile)
        command=[self.exe,'--input',video or self.fixtures/case['video'],'--profile',selected,'--output',target,'--no-video']
        if case['calibration']:command+=['--calibration',self.fixtures/case['calibration']]
        code=self.child(command,target/'native.log',60)
        if self.interrupted():return
        record=dict(id=identifier,group=group,scenario=case_name,parameters=parameters or {},status='error',exit_code=code)
        if code==0:
            try:
                rows=list(csv.DictReader((target/'sphere_track.csv').open()));truth=list(csv.DictReader((self.fixtures/case['truth']).open()))
                # Metrics use true parameters. The runtime receives the perturbed profile only.
                true_profile=json.loads((self.fixtures/case['profile']).read_text())
                metrics=evaluate(rows,truth,true_profile);summary=json.loads((target/'summary.json').read_text())
                full=[(r,g) for r,g in zip(rows,truth) if g['visible']=='1' and g['partial']=='0']
                coverage=sum(r['accepted']=='1' and math.hypot(float(r['x_m'])-float(g['X']),float(r['y_m'])-float(g['Y']))<=.002 for r,g in full)/len(full)
                record.update(status='ok',metrics=metrics,full_accurate_rate_2mm=coverage,
                              algorithm_ms=summary['algorithm_ms'],result_ready_ms=summary['result_ready_ms'])
            except Exception as e:record['error']=str(e)
        with self.results.open('a',encoding='utf-8') as f:f.write(json.dumps(record,allow_nan=False)+'\n');f.flush()
        self.records.append(record);self.completed.add(identifier)
        print(f'{len(self.records)} {group} {identifier} {record["status"]}',flush=True)
        self.report();self.update('running')

    def scan(self):
        reserve=min(self.args.soak_seconds,max(0,(self.deadline-time.monotonic())*.3))
        scan_end=self.deadline-reserve-15
        def available():return not self.interrupted() and time.monotonic()<scan_end and (not self.args.max_trials or len(self.records)<self.args.max_trials)
        for name in self.cases:
            if not available():return
            self.trial('anchor-'+name,'anchors',name)
        for axis in ['horizontal','vertical']:
            if not available():return
            def adjust(p):
                f=focal_from_fov(60,axis)
                p['assumed_intrinsics']['fx_px']=f;p['assumed_intrinsics']['fy_px']=f
            self.trial('fov-axis-'+axis,'fov_axis_mismatch','off_axis_height',adjust,parameters=dict(wrong_fov_axis=axis))
        offsets=[-.04+i*.004 for i in range(21)]
        combinations=list(itertools.product(offsets,offsets));random.Random(73193).shuffle(combinations)
        for i,(focal_error,diameter_error) in enumerate(combinations):
            if not available():return
            def adjust(p):
                for key in ['fx_px','fy_px']:p['assumed_intrinsics'][key]*=1+focal_error
                p['ball_diameter_m']*=1+diameter_error
            self.trial(f'calibration-{i:04}','calibration','off_axis_height',adjust,
                       parameters=dict(focal_relative_error=focal_error,diameter_relative_error=diameter_error))
        for i,(height_error,tilt_deg) in enumerate(itertools.product([-.005,-.003,-.001,0,.001,.003,.005],[-2,-1,-.5,0,.5,1,2])):
            if not available():return
            def adjust(p):
                p['motion_plane']['origin_camera_m'][2]+=height_error
                t=math.radians(tilt_deg);p['motion_plane']['axis_y_camera']=[0,math.sin(t),-math.cos(t)]
            self.trial(f'extrinsic-{i:03}','extrinsic','off_axis_height',adjust,parameters=dict(height_error_m=height_error,tilt_error_deg=tilt_deg))
        for i,(dx,dy) in enumerate(itertools.product([-5,-2,0,2,5],repeat=2)):
            if not available():return
            def adjust(p):p['assumed_intrinsics']['cx_px']+=dx;p['assumed_intrinsics']['cy_px']+=dy
            self.trial(f'principal-{i:03}','principal_point','off_axis_height',adjust,parameters=dict(dx_px=dx,dy_px=dy))
        parameters=list(itertools.product([.002,.01,.05,.2,1.,5.],[.25,.4,.6,1.]))
        variants=list(itertools.product(['off_axis_height','off_axis_distorted','abrupt_reversal','occlusion'],[0,3,8],[0,.7,1.2],[False,True]))
        random.Random(258).shuffle(variants)
        for variant,(name,noise,blur,vignette) in enumerate(variants):
            if not available():return
            video=self.out/'variants'/f'{variant:03}.mp4';video.parent.mkdir(exist_ok=True)
            if not video.exists():
                temporary_video=video.with_name(video.stem+'.tmp.mp4')
                filters=[]
                if vignette:filters.append('vignette=PI/5')
                if blur:filters.append(f'gblur=sigma={blur}')
                if noise:filters.append(f'noise=alls={noise}:allf=t+u:all_seed={73193+variant}')
                if not filters:shutil.copy2(self.fixtures/self.cases[name]['video'],video)
                else:
                    code=self.child([ff.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-i',self.fixtures/self.cases[name]['video'],
                                     '-vf',','.join(filters),'-an','-c:v','libx264','-preset','veryfast','-crf','14','-pix_fmt','yuv420p',temporary_video],
                                    self.out/'logs'/f'variant-{variant:03}.log',90)
                    if code:continue
                    temporary_video.replace(video)
            for j,(jerk,sigma) in enumerate(parameters):
                if not available():return
                def adjust(p):p['jerk_psd_m2_s5']=jerk;p['edge_sigma_px']=sigma
                self.trial(f'filter-{variant:03}-{j:02}','filter',name,adjust,video=video,
                           parameters=dict(variant=variant,noise_strength=noise,blur_sigma_px=blur,vignette=vignette,jerk_psd=jerk,edge_sigma_px=sigma))

    def soak(self):
        remaining=min(self.args.soak_seconds,self.deadline-time.monotonic()-10)
        if remaining<2 or self.stop.exists() or (self.out/'soak/analysis.json').exists():return
        self.phase='single-process-soak';self.current=None;self.update('running')
        target=self.out/'soak';target.mkdir(exist_ok=True);stop=target/'REQUEST_STOP'
        if stop.exists():stop.unlink()
        case=self.cases['soak_periodic']
        code=self.child([self.exe,'--input',self.fixtures/case['video'],'--profile',self.fixtures/case['profile'],'--output',target,
                         '--repeat-video','100000','--max-frames','2000000','--stop-file',stop,'--no-video'],
                        target/'native.log',remaining,graceful_stop=stop,telemetry=True)
        atomic(target/'completion.json',dict(exit_code=code,planned_seconds=remaining,ended_utc=timestamp(),
              note='Periodic synthetic replay. Native timing sample vectors grow with frames; RSS alone is not proof of a leak.'))
        trace=target/'sphere_track.csv'
        if code==0 and trace.exists():
            count=accepted=valid=scored=0;squares=[0.,0.,0.];maximum=0.;reservoir=[];rng=random.Random(73193)
            with trace.open() as f:
                for row in csv.DictReader(f):
                    count+=1;accepted+=row['accepted']=='1';valid+=row['state_valid']=='1'
                    if count<=30 or row['state_valid']!='1':continue
                    scored+=1
                    truth,_=trajectory('soak_periodic',float(row['time_s']))
                    errors=[math.hypot(float(row[a])-truth[x],float(row[b])-truth[y])
                            for a,b,x,y in [('x_m','y_m','X','Y'),('vx_m_s','vy_m_s','VX','VY'),('ax_m_s2','ay_m_s2','AX','AY')]]
                    for i,error in enumerate(errors):squares[i]+=error*error
                    maximum=max(maximum,errors[0])
                    if len(reservoir)<4096:reservoir.append(errors[0])
                    else:
                        k=rng.randrange(scored)
                        if k<4096:reservoir[k]=errors[0]
            denominator=max(1,scored);reservoir.sort()
            atomic(target/'analysis.json',dict(frames=count,scored_frames=scored,accepted_rate=accepted/max(1,count),valid_state_rate=valid/max(1,count),
                  conditional_rmse_position_m=math.sqrt(squares[0]/denominator),conditional_rmse_velocity_m_s=math.sqrt(squares[1]/denominator),
                  conditional_rmse_acceleration_m_s2=math.sqrt(squares[2]/denominator),max_position_error_m=maximum,
                  approximate_position_p95_m=reservoir[int(.95*(len(reservoir)-1))] if reservoir else None,
                  quantile_method='deterministic reservoir, at most 4096 valid samples',synthetic_only=True))

    def report(self):
        ok=[r for r in self.records if r['status']=='ok']
        lines=['# 对角FOV参数扫描与长跑','',f'更新UTC：{timestamp()}。完成{len(self.records)}项，成功执行{len(ok)}项。',
               '', '全部为本地合成回放，不调用LLM或网络；60°对角FOV为用户假设，仍非实拍标定。',
               '运行成功不等于测量准确，标定扰动试验故意包含错误参数。错误参数下拟合残差小也可能有系统位置偏差。',
               '', '| 分组 | 完成 | 成功执行 | 平均完整轮廓准确观测率（2 mm门槛） |','|---|---:|---:|---:|']
        for group in sorted({r['group'] for r in self.records}):
            rows=[r for r in self.records if r['group']==group];valid=[r for r in rows if r['status']=='ok']
            rate=sum(r['full_accurate_rate_2mm'] for r in valid)/len(valid) if valid else 0
            lines.append(f'| {group} | {len(rows)} | {len(valid)} | {rate*100:.1f}% |')
        filter_rows=[r for r in ok if r['group']=='filter'];groups={}
        for r in filter_rows:
            p=r['parameters'];key=(p['jerk_psd'],p['edge_sigma_px']);groups.setdefault(key,{})[p['variant']]=r
        common=set.intersection(*(set(v) for v in groups.values())) if len(groups)==24 else set()
        ranking=[]
        if common:
            for (jerk,sigma),rows in groups.items():
                selected=[rows[v] for v in common]
                def average(name):
                    values=[r['metrics'][name]['rmse'] for r in selected if r['metrics'][name]]
                    return sum(values)/len(values) if values else None
                ranking.append(dict(jerk_psd=jerk,edge_sigma_px=sigma,common_scenarios=len(common),
                    mean_full_accurate_rate=sum(r['full_accurate_rate_2mm'] for r in selected)/len(selected),
                    position_rmse_m=average('position_m'),velocity_rmse_m_s=average('velocity_m_s'),acceleration_rmse_m_s2=average('acceleration_m_s2'),
                    next_position_rmse_m=average('next_position_m'),
                    settling_delay_s=[e['settling_delay_s'] for r in selected for e in r['metrics'].get('velocity_settling',[])]))
            lines+=['','滤波比较仅使用所有24组参数都已完成的共同场景；不自动修改模型配置。','',
                    '| jerk PSD | 边缘sigma | 共同场景 | 准确观测率 | 位置RMSE | 速度RMSE | 加速度RMSE |','|---|---:|---:|---:|---:|---:|---:|']
            def display(value):return f'{value:.6g}' if value is not None else 'N/A'
            for r in sorted(ranking,key=lambda r:(-r['mean_full_accurate_rate'],r['velocity_rmse_m_s'] or 1e9)):
                lines.append(f'| {r["jerk_psd"]} | {r["edge_sigma_px"]} | {r["common_scenarios"]} | {r["mean_full_accurate_rate"]*100:.1f}% | {display(r["position_rmse_m"])} m | {display(r["velocity_rmse_m_s"])} m/s | {display(r["acceleration_rmse_m_s2"])} m/s² |')
        lines+=['','soak/保存单进程周期回放结果；telemetry.jsonl记录工作集和整卡GPU数据。工作集包含计时缓存增长，不能仅凭其上涨断言泄漏。',
                'results.jsonl保存每项参数与指标；trials/保存原始CSV和日志，可断点续跑。噪声/模糊/渐晕为说明性的压力模型，不是实际镜头或传感器标定。']
        soak=self.out/'soak/analysis.json'
        if soak.exists():
            s=json.loads(soak.read_text())
            lines+=['','## 单进程回放结果','',f'累计{s["frames"]}帧，接受率{s["accepted_rate"]*100:.2f}%，有效状态率{s["valid_state_rate"]*100:.2f}%。',
                    f'条件位置RMSE {s["conditional_rmse_position_m"]:.6g} m；速度RMSE {s["conditional_rmse_velocity_m_s"]:.6g} m/s；加速度RMSE {s["conditional_rmse_acceleration_m_s2"]:.6g} m/s²。',
                    '该回放使用2秒周期运动，跨循环位置与导数连续，属于离线吞吐/稳定性测试，不代表真实摄像头帧率。']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        atomic(self.out/'filter-comparison.json',dict(common_variants=sorted(common),candidates=ranking))

    def run(self):
        status='completed'
        try:
            self.prepare();self.scan();self.soak()
            if self.stop.exists():status='stopped'
            elif time.monotonic()>=self.deadline-15:status='budget_finished'
        except BaseException as e:
            status='failed';(self.out/'error.txt').write_text(repr(e),encoding='utf-8');raise
        finally:
            self.report();self.phase='finished';self.current=None;self.update(status)
            if self.lock.exists():self.lock.unlink()


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','status','stop'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--minutes',type=float,default=30)
    p.add_argument('--soak-seconds',type=float,default=300);p.add_argument('--resume',action='store_true')
    p.add_argument('--max-trials',type=int,default=0);p.add_argument('--opencv',type=Path,default=Path('E:/opencv-cuda-4.13.0'))
    args=p.parse_args()
    if args.action=='status':print((args.output/'progress.json').read_text());return
    if args.action=='stop':args.output.mkdir(parents=True,exist_ok=True);(args.output/'STOP').touch();print('Stop requested.');return
    if not 0<args.minutes<=240 or args.soak_seconds<0:raise ValueError('Invalid time budget')
    Study(args).run()


if __name__=='__main__':main()
