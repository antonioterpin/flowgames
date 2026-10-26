"""30 Hz CAN owner with cylinder-only shutdown and fixed ±200 RPM props.

Prepared before handoff: acquire the SAME exclusive lock only after the old
owner exits. No motor-stop command is sent to either propeller at any point.
"""
import argparse,json,math,os,signal,time
from pathlib import Path
from capture import ActuatorMyActuator,ActuatorConfigMyActuator,IDS,OUT,save_json

class CirculationActuator(ActuatorMyActuator):
    def stop(self):
        self._send_commands([(3,0.),(4,0.),(5,0.),(8,-1.),(20,1.)])
    def close(self):
        if self._closed:return
        self.stop()
        # Base close sends emergency-stop only to the cylinder IDs, then
        # releases this process's bus handle. Props keep their last speed.
        self.motor_ids=[3,4,5]
        super().close()

p=argparse.ArgumentParser();p.add_argument('--handoff-pid',type=int);args=p.parse_args()
if args.handoff_pid:
    cmd=Path(f'/proc/{args.handoff_pid}/cmdline').read_bytes()
    if b'scripts/pinball_specialization/hold_controller.py' not in cmd:raise RuntimeError('Unexpected handoff target')
    current=json.loads((OUT/'site/hardware.json').read_text())
    assert current['command_rpm']['8']==-200 and current['command_rpm']['20']==200
    assert all(current['command_rpm'][str(i)]==0 for i in (3,4,5))
    # SIGTERM runs the old owner's all-motor stop. SIGKILL releases its OS
    # lock without sending that prohibited command; motors hold last speeds.
    os.kill(args.handoff_pid,signal.SIGKILL)
    deadline=time.monotonic()+2
    while Path(f'/proc/{args.handoff_pid}').exists() and time.monotonic()<deadline:time.sleep(.005)

stop=False
def finish(sig,frame):
    global stop
    stop=True
for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,finish)
a=None
try:
    a=CirculationActuator(ActuatorConfigMyActuator(name='pinball-fixed-propellers-fast',actuator_model='MyActuator',actuation_mode='speed',motor_ids=IDS,max_actuation_speed=(300,300,300,200,200),channel=0))
    deadline=time.monotonic()
    while not stop:
        now=time.time();cyl=[0.,0.,0.];trial='idle'
        try:
            request=json.loads((OUT/'cylinder_request.json').read_text())
            if now<request.get('deadline_unix',0):cyl=request['cylinders_rpm'];trial=request.get('trial','requested')
        except FileNotFoundError:pass
        if len(cyl)!=3 or any(not math.isfinite(x) or abs(x)>300 for x in cyl):raise ValueError('Invalid cylinder RPM')
        command=dict(zip(IDS,cyl+[-200.,200.]))
        a.apply({mid:rpm/(300 if mid in (3,4,5) else 200) for mid,rpm in command.items()})
        measured=a._get_feedback().tolist()
        save_json(OUT/'site/hardware.json',dict(state='holding',owner_pid=os.getpid(),rate_hz=30,trial=trial,updated_unix=time.time(),command_rpm=command,measured_rpm=dict(zip(IDS,measured)),propeller_requirement='8=-200 RPM; 20=+200 RPM; invariant'))
        deadline=max(deadline+1/30,time.monotonic());time.sleep(max(0,deadline-time.monotonic()))
finally:
    if a is not None:a.close()
