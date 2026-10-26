"""Own CAN continuously: propellers FIXED at 8=-200 / 20=+200 RPM.

Only cylinder commands are accepted. Expired requests zero cylinders while
preserving the user-required circulation. SIGTERM/SIGINT stops all hardware.
"""
import json
import math
import signal
import time
from pathlib import Path
from capture import ActuatorMyActuator,ActuatorConfigMyActuator,IDS,OUT,save_json

REQUEST=OUT/'cylinder_request.json'
stop=False

def finish(sig,frame):
    global stop
    stop=True

for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,finish)
actuator=None
try:
    actuator=ActuatorMyActuator(ActuatorConfigMyActuator(name='pinball-fixed-propellers',actuator_model='MyActuator',actuation_mode='speed',motor_ids=IDS,max_actuation_speed=(300,300,300,200,200),channel=0))
    print('Initial RPM',actuator._get_feedback().tolist(),flush=True)
    last_check=0;last_command=None
    while not stop:
        now=time.time();cylinders=[0.,0.,0.];trial='idle'
        if REQUEST.exists():
            request=json.loads(REQUEST.read_text())
            if now<request.get('deadline_unix',0):
                cylinders=request['cylinders_rpm'];trial=request.get('trial','requested')
        if len(cylinders)!=3 or any(not math.isfinite(x) or abs(x)>300 for x in cylinders):
            raise ValueError('Cylinder request must contain three finite RPM values within ±300')
        command=dict(zip(IDS,cylinders+[-200.,200.]))
        # Refresh all fixed speeds every 50 ms. No input can alter propellers.
        actuator.apply({mid:rpm/(300 if mid in (3,4,5) else 200) for mid,rpm in command.items()})
        if now-last_check>.5:
            measured=actuator._get_feedback().tolist()
            save_json(OUT/'site/hardware.json',dict(state='holding',trial=trial,updated_unix=now,command_rpm=command,measured_rpm=dict(zip(IDS,measured)),propeller_requirement='8=-200 RPM; 20=+200 RPM; invariant'))
            if command!=last_command:
                print('HOLD',command,'measured',measured,flush=True);last_command=command
            last_check=now
        time.sleep(.05)
finally:
    if actuator is not None:
        actuator.stop();time.sleep(.3)
        measured=actuator._get_feedback().tolist();actuator.close()
        save_json(OUT/'site/hardware.json',dict(state='stopped',updated_unix=time.time(),measured_rpm=dict(zip(IDS,measured))))
        print('STOPPED',measured,flush=True)
