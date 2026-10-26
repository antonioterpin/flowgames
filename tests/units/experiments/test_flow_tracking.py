"""Physical target definition, timing boundaries and observation isolation."""
from types import SimpleNamespace

from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
import numpy as np
import pytest

from experiments.drag_control.setup_v1.build_config import build_motor_layout
from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask, flow_imbalance
from experiments.drag_control.setup_v1.process_configs import build_process_configs


def packet(elapsed, imbalance, sequence=7):
    field = np.zeros((16,16,2),np.float32)
    field[:,:,0] = imbalance
    return np.concatenate(([elapsed,sequence],field.ravel())).reshape(257,2)


@pytest.mark.parametrize('t,target', [(0,-.65),(14.999,-.65),(15,2.39),(29.999,2.39),(30,-.65),(45,2.39),(60,-.65)])
def test_square_wave_uses_seconds(t,target):
    task=FlowTrackingTask((-.65,2.39))
    assert task.target(t)==target
    assert task.diagnostics(packet(t,target))['reward']==pytest.approx(0,abs=1e-7)


def test_coarse_half_means_and_uniform_translation_invariance():
    field=np.zeros((16,16,2),np.float32)
    # Display lower half is native upper half: stronger leftward motion there.
    field[:8,:,0]=-3
    field[8:,:,0]=-1
    assert flow_imbalance(field)==2
    field+=np.array([8,47])
    assert flow_imbalance(field)==2
    with pytest.raises(ValueError,match='16,16,2'):
        flow_imbalance(np.zeros((720,768,2)))


def test_no_flow_target_observation_does_not_leak_measured_flow():
    task=FlowTrackingTask((-.65,2.39))
    a,b=packet(20,-100),packet(20,100)
    np.testing.assert_array_equal(task.observation(a),task.observation(b))
    assert task.observation(a).shape==(2,)
    state=SimpleNamespace(latest_measurements={task.reference_topic:packet(20,-.65)},agents={'agent0':SimpleNamespace(n_steps=0)})
    assert task(state)==pytest.approx(-1)
    # Step count cannot postpone the switch or advance it on stalls.
    state.agents['agent0'].n_steps=9000
    assert task(state)==pytest.approx(-1)


def test_reference_packet_avoids_per_component_scalar_logging():
    from flowgames.environment.env import FlowGamesEnvironment
    assert not FlowGamesEnvironment._should_log_measurement(packet(20,2))


def test_reference_publisher_preserves_grid_and_episode_time(monkeypatch):
    from flowgames.vision import camera_launcher as module
    task=FlowTrackingTask((-2,0))
    fields=[];metrics=[];published=[]
    monkeypatch.setattr(module.logging_state,'episode_start_time',100.0)
    monkeypatch.setattr(module.logging_state,'episode_number',3)
    monkeypatch.setattr(module,'log_payload',lambda **kw:fields.append(kw))
    monkeypatch.setattr(module,'log_value',lambda **kw:metrics.append(kw))
    publisher=SimpleNamespace(name='vision',publish=lambda *a:published.append(a))
    config={'topic':task.reference_topic,'diagnostics':task.diagnostics}
    field=packet(15,0)[1:].reshape(16,16,2)
    assert module._publish_reference_flow(publisher,field,config,sequence=42,started_at=115)
    assert published[0][1].shape==(257,2)
    assert published[0][1][0].tolist()==[15,42]
    assert task.observation(published[0][1]).tolist()==[0,0]
    np.testing.assert_array_equal(fields[0]['value'],field)
    assert fields[0]['prefix']=='vision/reference_flow/episode3'
    assert len(metrics)==9  # no 512-component scalar expansion
    assert not module._publish_reference_flow(publisher,field,config,sequence=41,started_at=99)
    monkeypatch.setattr(module.logging_state,'episode_start_time',None)
    assert not module._publish_reference_flow(publisher,field,config,sequence=43,started_at=130)
    assert len(published)==1


def test_invalid_reference_is_not_silently_rewarded():
    task=FlowTrackingTask((-.65,2.39))
    for p in [packet(-1,0),np.zeros(513),packet(float('nan'),0)]:
        with pytest.raises(ValueError):
            task.diagnostics(p)


def test_still_target_penalizes_motion_with_zero_spatial_mean():
    task=FlowTrackingTask((-2,0))
    p=packet(20,0)
    p[1:129,0]=2
    p[129:,0]=-2
    assert p[1:,0].mean()==0
    assert task.diagnostics(p)['error']==2
    assert task.diagnostics(p)['reward']==-1
    assert task.diagnostics(packet(0,-2))['reward']==0
    assert task.diagnostics(packet(15,0))['reward']==0
    p=packet(15,0);p[1:,1]=2
    assert task.diagnostics(p)['reward']==-1


@pytest.mark.parametrize('case',['tunings','regions','no_flow'])
def test_tracking_preset_preserves_motors_and_reuses_art_reward(case):
    with initialize_config_module(config_module='experiments.drag_control.setup_v1.configs',version_base=None):
        c=OmegaConf.to_container(compose(config_name='config',overrides=['+experiment=pinball_flow_tracking',f'art_case={case}']),resolve=True)
    assert c['mode']=='flow_tracking'
    assert c['flow_tracking']['phase_durations_seconds']==[5,20,5]
    assert c['flow_tracking']['bottom_target']==-2
    assert c['agent']['phase_clock_hz']==pytest.approx(1/30)
    assert c['agent']['max_episodes']==200
    assert c['control_hz']==10
    assert c['max_steps_per_episode']==300
    assert c['reset_settle_s']==10
    layout=build_motor_layout(prop_ids=c['propellers']['prop_ids'],prop_speeds_rpm=c['propellers']['prop_speeds_rpm'],cylinder_ids=c['cylinders']['cylinder_ids'],cylinder_max_rpm=c['cylinder_max_rpm'])
    assert layout.motor_ids==[3,4,5,8,20]
    assert layout.reset_baseline==[0,0,0,-1,1]
    assert layout.max_actuation_speed==[150,150,150,200,200]
    processes=build_process_configs(agent_type=c['agent']['type'],layout=layout,flow_field=c['agent']['flow'],estimator=c['agent']['estimator'],vision_overrides=c['vision'],max_episodes=15,max_steps_per_episode=1800,model_save_path='/tmp/flow-tracking/model',logdir='/tmp/flow-tracking/logs',flow_tracking=c['flow_tracking'])
    vision=processes['vision']['config']
    assert 'torque' not in processes
    assert vision['flow_filter_configs']==[{'type':'AverageFilter','parameters':{'window_size':3}}]
    assert vision['publish']['flow'] is True
    assert vision['reference_flow']['reuse_primary'] is True
    assert c['flow_tracking']['measurement_estimator']=='pinball_dis_art'
    obs=processes['agent0']['config']['env_wrapper_config']['obs_shapes']
    assert 'torque.filtered' not in obs
    assert obs['vision.flow_reference']==(2,)
    assert ('vision.flow' in obs) is (case!='no_flow')
    if case=='no_flow':
        assert vision['ff_estimator_config']==vision['reference_flow']['estimator_config']


@pytest.mark.parametrize('case',['tunings','no_flow'])
def test_entrypoint_wires_fresh_reference_and_target_filter(monkeypatch,tmp_path,case):
    """Exercise composition up to the existing physical launcher boundary."""
    from experiments.drag_control.setup_v1 import run
    with initialize_config_module(config_module='experiments.drag_control.setup_v1.configs',version_base=None):
        c=compose(config_name='config',overrides=['+experiment=pinball_flow_tracking',f'art_case={case}','viewer=false'])
    captured={}
    monkeypatch.setattr(run.HydraConfig,'get',lambda:SimpleNamespace(runtime=SimpleNamespace(output_dir=str(tmp_path))))
    monkeypatch.setattr(run.gg,'attach',lambda *a,**kw:None)
    monkeypatch.setattr(run,'maybe_start_channel',lambda *a,**kw:None)
    monkeypatch.setattr(run,'run_flowgames_experiment',lambda **kw:captured.update(kw))
    run.main.__wrapped__(c)
    a=captured['agents_config'].agents['agent0']
    assert a.async_obs is True
    assert 'torque.filtered' not in a.obs_spec
    assert 'vision.flow_reference' in a.obs_spec
    assert ('vision.flow' in a.obs_spec) is (case=='tunings')
    assert a.obs_filters['vision.flow_reference'](packet(16,100)).tolist()==[0,-2]
    task=captured['reward_fns']['flow_tracking']
    state=SimpleNamespace(latest_measurements={'vision.flow_reference':packet(16,-2)})
    assert task(state)==-.5
    env=captured['env_config']
    assert env['startup_spec']==[]
    assert captured['process_configs']['filter_bank']['config']['sampling_hz']==10
    assert captured['process_configs']['vision']['config']['sampling_hz']['flow']==30
    assert 'torque' not in env['command_topics']
    commands=[(node,cmd) for stage in env['reset_spec'] for node,cmd in stage]
    assert [cmd.command for _,cmd in commands]==['set_actuators','sleep']
    assert commands[0][1].data['values']==[0,0,0,-1,1]
    assert commands[1][1].data['duration']==10
    from flowgames.environment.utils import config_validation
    config_validation(env,captured['agents_config'],captured['network_config'],
                      captured['process_configs'],captured['launcher_fns'],captured['reward_fns'])


@pytest.mark.parametrize('t,top',[(0,-2),(4.999,-2),(5,0),(9.999,0),(10,-2),(15,0)])
def test_five_second_spatial_schedule(t,top):
    task=FlowTrackingTask((-2,0),hold_seconds=5,bottom_target=-2)
    display=np.flip(task.target_field(t),axis=0)
    assert np.all(display[:8,:,0]==top)
    assert np.all(display[8:,:,0]==-2)


@pytest.mark.parametrize('t,top',[(0,-2),(14.999,-2),(15,0),(29.999,0),(30,-2),(45,0)])
def test_spatial_targets_follow_display_orientation(t,top):
    task=FlowTrackingTask((-2,0),bottom_target=-2)
    native=task.target_field(t)
    display=np.flip(native,axis=0)
    np.testing.assert_array_equal(display[:8,:,0],np.full((8,16),top))
    np.testing.assert_array_equal(display[8:,:,0],np.full((8,16),-2))
    assert not native[...,1].any()
    p=packet(t,0);p[1:]=native.reshape(256,2)
    assert task.diagnostics(p)['reward']==0
    assert task.observation(p).tolist()==[top,-2]


def test_spatial_reward_is_per_vector_l2_divided_by_two():
    task=FlowTrackingTask((-2,0),bottom_target=-2)
    # Wrong uniform or stationary field misses exactly half the split target.
    assert task.diagnostics(packet(15,-2))['reward']==-.5
    assert task.diagnostics(packet(15,0))['reward']==-.5
    p=packet(15,0);p[1:]=task.target_field(15).reshape(256,2)+[3,4]
    assert task.diagnostics(p)['error']==5
    assert task.diagnostics(p)['reward']==-2.5  # L2, not L1; no clipping.
    # Correct speed in the wrong half must not be accepted.
    p[1:]=np.flip(task.target_field(15),axis=0).reshape(256,2)
    assert task.diagnostics(p)['reward']==-1


@pytest.mark.parametrize('t,index', [(0,0),(4.999,0),(5,1),(10,1),(20,1),(24.999,1),(25,0),(29.999,0),(30,0),(35,0)])
def test_unequal_episode_phases_share_reward_and_observation(t,index):
    task=FlowTrackingTask.from_config(dict(waveform='square',targets=[-2,0],bottom_target=-2,phase_durations_seconds=[5,20,5]))
    p=packet(t,0);p[1:]=task.target_field(t).reshape(256,2)
    top=(-2,0)[index]
    display=np.flip(task.target_field(t),axis=0)
    assert np.all(display[:8,:,0]==top)
    assert np.all(display[8:,:,0]==-2)
    assert not display[...,1].any()
    assert task.observation(p).tolist()==[top,-2]
    assert task.diagnostics(p)['target_index']==index
    assert task.diagnostics(p)['reward']==0


@pytest.mark.parametrize('durations',[(),(5,0,5),(5,-20,5),(float('nan'),),(float('inf'),)])
def test_invalid_episode_schedule(durations):
    with pytest.raises(ValueError,match='positive finite'):
        FlowTrackingTask((-2,0),phase_durations_seconds=durations)
