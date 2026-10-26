"""Replay the real publisher computations on saved images, without a camera."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from common import ROOT
from experiments.drag_control.setup_v1.build_config import build_motor_layout
from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask
from experiments.drag_control.setup_v1.process_configs import build_process_configs
from flowgames.vision.publisher import ImagePublisher
from flowgames.logging import logging_state

OUT=ROOT/'results/pinball_specialization/flow_targets_20261026'
SESSION=ROOT/'results/pinball_specialization/art_training/session_20261025T2358Z'
with initialize_config_module(config_module='experiments.drag_control.setup_v1.configs',version_base=None):
    c=OmegaConf.to_container(compose(config_name='config',overrides=['+experiment=pinball_flow_tracking']),resolve=True)
layout=build_motor_layout(prop_ids=c['propellers']['prop_ids'],prop_speeds_rpm=c['propellers']['prop_speeds_rpm'],cylinder_ids=c['cylinders']['cylinder_ids'],cylinder_max_rpm=c['cylinder_max_rpm'])
configs=build_process_configs(agent_type='dreamer',layout=layout,flow_field=True,estimator=c['agent']['estimator'],vision_overrides=c['vision'],max_episodes=15,max_steps_per_episode=1800,model_save_path='/tmp/flow-tracking/model',logdir='/tmp/flow-tracking/logs',flow_tracking=c['flow_tracking'])
task=FlowTrackingTask.from_config(c['flow_tracking'])
# Construct only the computation methods; never initialize ComponentNode,
# camera, laser, TinyROS, torque or motors.
node=object.__new__(ImagePublisher)
node.config=configs['vision']['config'];node.name='offline_verification'
node.pub_flow=True;node.flow_height=node.flow_width=16;node.warmup_iters=1
node.key=jax.random.PRNGKey(0);node._ground_truth_flow=False
node._summary_logger=SimpleNamespace(info=lambda *a,**k:None)
logging_state.episodic_enabled=False
node._init_flow_estimator(np.zeros((896,1028),np.uint8))
node._init_reference_flow(np.zeros((896,1028),np.uint8))
rows=pq.read_table(OUT/'fields.parquet',filters=[('model','=','Fixed'),('split','=','val')]).to_pylist()
selected=[r for r in rows if r['pair_ordinal'] in (0,915,1798)]
checks=[]
for r in selected:
    a,b=[jnp.asarray(np.asarray(Image.open(SESSION/'dis'/r[k])),dtype=jnp.float32) for k in ('frame1','frame2')]
    primary=node.compute_flow(a,b)
    reference=np.asarray(node.compute_reference_flow(a,b,primary))
    expected=np.stack([r['u'],r['v']],axis=-1).reshape(16,16,2)
    error=float(np.max(np.abs(reference-expected)))
    assert error<.001,(r['frame1'],error)
    assert np.asarray(primary).shape==(16,16,2)
    for elapsed,target in [(0,-2),(14.999,-2),(15,2),(29.999,2),(30,-2),(45,2)]:
        packet=np.concatenate(([elapsed,r['pair_ordinal']],reference.ravel())).reshape(257,2)
        assert task.observation(packet)[0]==target
        assert task.diagnostics(packet)['reward']<=0
    checks.append(dict(frame1=r['frame1'],label=r['label'],reference_max_abs_error=error,
        choice=int(np.asarray(node.ff_estimator_state['choices']).item())))
    print(checks[-1],flush=True)
times=[]
for i in range(110):
    start=time.perf_counter_ns()
    primary=node.compute_flow(a,b)
    np.asarray(primary)
    ref=node.compute_reference_flow(a,b,primary)
    np.asarray(ref)
    if i>=10:times.append((time.perf_counter_ns()-start)/1e6)
result=dict(prepared=True,physical_run_started=False,targets=list(task.targets),hold_seconds=15,
    grid=[16,16,2],checks=checks,devices=[str(d) for d in jax.devices()],
    combined_pipeline_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),maximum=float(max(times)),samples=len(times),
        scope='Saved corrected frames resident on GPU; ART preprocessing/selection/DIS + fixed reference preprocessing/DIS, both 16x16 resizes, host synchronization. Excludes acquisition/upload/transport/controller.'),
    policy_observation='ART 16x16 flow + target; reference field filtered out',
    no_flow_observation='Target only from reference packet; no measured flow')
(OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['combined_pipeline_ms']),flush=True)
