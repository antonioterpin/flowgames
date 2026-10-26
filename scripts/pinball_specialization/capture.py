"""Bounded v1 pinball recording; fixed camera config and explicit motor IDs."""
import argparse
import dataclasses
import json
import os
import fcntl
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from pypylon import pylon

from flowgames.actuation.hw.myactuator import actuator as actuator_module
from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator
from flowgames.can import CanBusLock
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.local_config import apply_local_overlay
from live_assets import publish_live
from flowgames.vision.camera import TriggeredCameraConfig
from flowgames.vision.hw.optolution import OptolutionCamera

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/pinball_specialization'
IDS = (3, 4, 5, 8, 20)

class ExclusiveExistingBusLock(CanBusLock):
    """Same shared lock inode; avoid Linux protected_regular O_CREAT denial.

    This experiment takes EXCLUSIVE ownership, including against other runs.
    No lock is deleted, relocated, or skipped.
    """
    def acquire(self):
        if self._fd is not None:
            return
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            fd = os.open(self.path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd

actuator_module.CanBusLock = ExclusiveExistingBusLock

def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

class SharedActuator:
    """Cylinder-only interface to the persistent fixed-propeller CAN owner."""
    def __init__(self, trial, deadline_seconds):
        self.trial=trial;self.deadline_seconds=deadline_seconds
        self.cylinders=[0.,0.,0.]
        self._get_feedback()
    def apply(self, command):
        for mid,value in command.items():
            if mid in (8,20):
                assert value == (-1 if mid==8 else 1), 'Propeller invariant'
            else:
                self.cylinders[(3,4,5).index(mid)]=value*300
        save_json(OUT/'cylinder_request.json',dict(cylinders_rpm=self.cylinders,trial=self.trial,deadline_unix=time.time()+self.deadline_seconds))
    def _get_feedback(self):
        state=json.loads((OUT/'site/hardware.json').read_text())
        if state['state']!='holding' or time.time()-state['updated_unix']>2:
            raise RuntimeError('Fixed-propeller controller is not providing fresh feedback')
        assert state['command_rpm']['8']==-200 and state['command_rpm']['20']==200
        return np.array([state['measured_rpm'][str(mid)] for mid in IDS])
    def stop(self):
        self.cylinders=[0.,0.,0.]
        save_json(OUT/'cylinder_request.json',dict(cylinders_rpm=self.cylinders,trial='idle',deadline_unix=time.time()+1))
    def close(self):
        self.stop()


def interrupted(sig, frame):
    raise KeyboardInterrupt(f'signal {sig}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--settle', type=float, default=20)
    p.add_argument('--frames', type=int, default=120)
    p.add_argument('--propeller-rpm',type=float,default=200)
    p.add_argument('--trial', default='initial')
    p.add_argument('--uncompressed', action='store_true', help='Write identical NPZ arrays without compression to keep recording turnover short')
    p.add_argument('--regimes', default='zero,positive,negative,counter,reverse,front')
    args = p.parse_args()
    if args.propeller_rpm != 200:
        raise ValueError('User constraint: propellers MUST remain 8=-200 and 20=+200 RPM in every trial')
    presets = {
        'sine1': [0,0,0], 'sine2': [0,0,0], 'sineopposed1': [0,0,0],
        'sine_front1': [0,0,0], 'sine_front2': [0,0,0],
        'sine_rearopposed1': [0,0,0], 'sine_rearopposed2': [0,0,0],
        'reverse300': [-300,300,0],
        'counter300': [300,-300,0], 'jet300': [300,-300,300],
        'zero': [0, 0, 0], 'positive': [150, 150, 150],
        'negative': [-150, -150, -150], 'counter': [150, -150, 0],
        'reverse': [-150, 150, 0], 'front': [0, 0, 150],
        'rearrightnegative': [-150,0,0], 'rearrightpositive': [150,0,0],
        'rearleft': [0,150,0], 'reverse_frontpositive': [-150,150,150],
        'counter_frontnegative': [150,-150,-150],
        'frontnegative': [0, 0, -150], 'jetforward': [150, -150, 150],
        'jetreverse': [-150, 150, -150], 'opposingfront': [150, 150, -150],
        'opposingback': [-150, -150, 150],
        'positive300': [300, 300, 300], 'negative300': [-300, -300, -300],
    }
    regimes = [(name, presets[name]) for name in args.regimes.split(',')]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    cfg = yaml.safe_load((ROOT/'src/experiments/shared/configs/camera_optolution.yaml').read_text())
    cfg = apply_local_overlay('camera_optolution', cfg, path='/home/antonioterpin/configs_exp/local.yaml')['camera_config']
    # Null laser port is pruned by overlay loader; retain dataclass fallback.
    config = TriggeredCameraConfig(**cfg)
    save_json(OUT/'camera_config.json', dataclasses.asdict(config))
    if not (OUT/'preprocessing.yaml').exists():
        (OUT/'preprocessing.yaml').write_text(Path('/home/antonioterpin/configs_exp/preprocess_cylinder.yaml').read_text())
    actuator = None
    camera = None
    telemetry = []
    started = time.monotonic()
    try:
        actuator = SharedActuator(args.trial, args.settle+args.frames/30+30)
        print('Initial fresh RPM:', actuator._get_feedback().tolist(), flush=True)
        camera = OptolutionCamera(config)
        camera.start()
        for name, rpms in regimes:
            regime_start=time.monotonic()
            sine_freq=(2 if name.endswith('2') else 1) if name.startswith('sine') else 0
            if name.startswith('sine_front'): amplitudes=np.array([0,0,150])
            elif name.startswith('sine_rearopposed'): amplitudes=np.array([150,-150,0])
            elif name=='sineopposed1': amplitudes=np.array([150,-150,150])
            else: amplitudes=np.array([150,150,150]) if sine_freq else np.zeros(3)
            command = dict(zip(IDS, rpms+[-args.propeller_rpm, args.propeller_rpm]))
            assert all(abs(command[i]) <= (300 if i in (3,4,5) else 200) for i in IDS)
            actuator.apply({mid: rpm/(300 if mid in (3,4,5) else 200) for mid,rpm in command.items()})
            status = {'state':'recording', 'trial':args.trial, 'regime':name,
                      'command_rpm':command, 'settle_seconds':args.settle,
                      'updated_unix':time.time()}
            save_json(OUT/'site/status.json', status)
            print('SET', name, command, 'sine_Hz',sine_freq,'amplitude',amplitudes.tolist(), flush=True)
            def update_sine():
                if sine_freq:
                    targets=amplitudes*np.sin(2*np.pi*sine_freq*(time.monotonic()-regime_start))
                    command.update(dict(zip((3,4,5),targets.tolist())))
                    actuator.apply({mid: command[mid]/300 for mid in (3,4,5)})
            deadline = time.monotonic()+args.settle
            next_check = 0
            last_preview=0
            while time.monotonic() < deadline:
                result = camera.camera.RetrieveResult(3000, pylon.TimeoutHandling_ThrowException)
                preview_raw=np.array(result.Array,copy=True) if time.monotonic()-last_preview>1 else None
                preview_block=int(result.BlockID)
                result.Release()
                update_sine()
                if preview_raw is not None:
                    publish_live(preview_raw,preview_block,config,mode='settling '+name);last_preview=time.monotonic()
                if time.monotonic() > next_check:
                    measured = actuator._get_feedback().tolist()
                    telemetry.append({'t':time.monotonic()-started, 'regime':name, 'command':dict(command), 'rpm':measured})
                    if deadline-time.monotonic()<args.settle-3:
                        # Feedback arrives every ~0.5 s, so an instantaneous sine tracking
                        # error would alias the drive. Enforce amplitude/propeller bounds.
                        if sine_freq:
                            bad=any(abs(v)>180 for v in measured[:3]) or max(abs(measured[j]-command[IDS[j]]) for j in (3,4))>30
                        else:
                            bad=max(abs(measured[j]-command[mid]) for j,mid in enumerate(IDS))>30
                        if bad: raise RuntimeError(f'RPM bounds/tracking error: {measured} vs {command}')
                    next_check = time.monotonic()+1
            frames, stamps, blocks, frame_commands = [], [], [], []
            frame_host_times=[];feedback_samples=[];last_feedback_stamp=None
            for i in range(args.frames):
                result = camera.camera.RetrieveResult(3000, pylon.TimeoutHandling_ThrowException)
                try:
                    if not result.GrabSucceeded():
                        raise RuntimeError(f'Camera failure {result.ErrorDescription}')
                    frames.append(np.array(result.Array, copy=True))
                    stamps.append(int(result.TimeStamp))
                    blocks.append(int(result.BlockID))
                    frame_commands.append(list(command.values()))
                    frame_host_times.append(time.time())
                    feedback=json.loads((OUT/'site/hardware.json').read_text())
                    if feedback['updated_unix']!=last_feedback_stamp:
                        feedback_samples.append(feedback);last_feedback_stamp=feedback['updated_unix']
                finally:
                    result.Release()
                update_sine()
                if time.monotonic()-last_preview>1:
                    publish_live(frames[-1],blocks[-1],config,mode='recording '+name);last_preview=time.monotonic()
            measured = actuator._get_feedback().tolist()
            capture = OUT/'captures'/f'{args.trial}_{name}.npz'
            save_capture = np.savez if args.uncompressed else np.savez_compressed
            save_capture(capture, frames=np.stack(frames), timestamps_ns=np.array(stamps,dtype=np.int64), block_ids=np.array(blocks,dtype=np.int64), command_rpm=np.array(rpms+[-args.propeller_rpm,args.propeller_rpm]),frame_command_rpm=np.array(frame_commands),frame_host_unix=np.array(frame_host_times),feedback_samples_json=np.array(json.dumps(feedback_samples)),feedback_sampling_note=np.array('Fresh feedback snapshots approximately every 0.5 s; insufficient for unaliased 1/2 Hz waveform verification. Command trajectory is logged per frame.'),sine_frequency_hz=sine_freq,sine_amplitude_rpm=amplitudes, motor_ids=np.array(IDS), measured_rpm=measured)
            cv2.imwrite(str(OUT/'site'/f'{args.trial}_{name}.jpg'), camera.rectify(frames[0]))
            print('SAVED', capture.name, 'feedback', measured, 'dt_ms', np.percentile(np.diff(stamps)/1e6,[0,25,50,75,100]).tolist(), flush=True)
            save_json(OUT/f'telemetry_{args.trial}.json', telemetry)
    finally:
        shutdown = {}
        if actuator is not None:
            try:
                actuator.stop()
                time.sleep(.8)
                shutdown['final_rpm'] = actuator._get_feedback().tolist()
            finally:
                actuator.close()
        if camera is not None:
            camera.close()
            save_json(OUT/'site/live.json',dict(state='stopped',laser='disabled',updated_unix=time.time()))
        shutdown.update(command_rpm={3:0,4:0,5:0,8:-200,20:200},state='circulation_held', updated_unix=time.time(), trial=args.trial)
        save_json(OUT/'site/status.json', shutdown)
        save_json(OUT/f'telemetry_{args.trial}.json', telemetry)
        print('SHUTDOWN', shutdown, flush=True)

if __name__ == '__main__':
    main()
