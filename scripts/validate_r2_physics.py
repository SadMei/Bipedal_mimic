"""Exercise R2 in actual MuJoCo/Warp, including partial resets and the PD clock."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tasks.supermimic.config.physics_cfg import R2_PD
from src.tasks.supermimic.config.task_cfg import FoundationConfig
from src.tasks.supermimic.env import SuperMimicEnv
from src.tasks.supermimic.models.reduced_ankle import ReducedAnkleActuator
from src.tasks.supermimic.rl.online_training import simulation_parameters


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--device',default='cuda:0')
  parser.add_argument('--steps',type=int,default=300)
  parser.add_argument('--num-envs',type=int,default=32)
  parser.add_argument('--output',type=Path,required=True)
  parser.add_argument('--physics-profile',default='amp_r2',choices=('amp_r2','amp_r2_calibrated'))
  args=parser.parse_args()
  torch.set_num_threads(4)
  env=SuperMimicEnv(FoundationConfig.training(robot='bsrl_12dof',physics_profile=args.physics_profile,
    num_envs=args.num_envs,clips=('walk1_subject1','run1_subject2')),device=args.device,diagnostics_dir=args.output.parent/'ankle_fault_test')
  try:
    if args.physics_profile == 'amp_r2_calibrated':
      from src.tasks.supermimic.models.calibrated_audit import audit_calibrated_plant
      calibration_report=audit_calibrated_plant(env)
    wrappers=env.robot.actuators
    ankle=next(a.base_actuator for a in wrappers if isinstance(a.base_actuator,ReducedAnkleActuator))
    tr=ankle.transmission
    import mujoco
    for name in ankle.target_names:
      joint=env.sim.mj_model.joint('robot/'+name)
      assert not bool(env.sim.mj_model.jnt_actfrclimited[joint.id])
    # Physical joint zeros must remain nominal; only target offsets are drawn.
    default_qpos=env.sim.get_default_field('qpos0')
    actual_qpos=env.sim.model.qpos0[:]
    torch.testing.assert_close(actual_qpos,default_qpos.expand_as(actual_qpos))
    action=env.action_manager.get_term('joint_pos')
    torch.testing.assert_close(action._offset,env.robot.data.default_joint_pos[:,action._target_ids])
    from src.tasks.supermimic.models.kinematics import G1Kinematics, robot_metadata
    decoder=G1Kinematics(robot_metadata('bsrl_12dof',args.physics_profile)).to(env.device)
    state=env.read_state()
    reference=env.library.get_frame(env.motion_id,env.frame_id)
    clean,_=env._observations(state,reference)
    decoded=decoder.observation(state,env.previous_action,env.context,reference['body_quat_w'],
      relative_orientation=env.foundation_config.relative_orientation,
      motion_anchor_orientation=env.foundation_config.motion_anchor_ori_b)
    torch.testing.assert_close(clean,decoded,atol=2e-5,rtol=2e-5)
    expected=state[:,7:19]-env.robot.data.default_joint_pos[:,env.semantic_joint_ids]
    expected+=env.robot.data.encoder_bias[:,env.semantic_joint_ids]
    torch.testing.assert_close(clean[:,:12],expected,atol=2e-6,rtol=2e-6)
    bounds={key:[float(getattr(tr,key).min()),float(getattr(tr,key).max())]
            for key in ('ratio','strength','response_time')}
    gains=[]
    for wrapper in wrappers:
      a=wrapper.base_actuator
      for j,name in enumerate(a.target_names):
        axis=name.removeprefix('joint_left_').removeprefix('joint_right_')
        kp,kd=R2_PD[axis]
        assert ((a.stiffness[:,j]>=kp*.8-1e-4)&(a.stiffness[:,j]<=kp*1.2+1e-4)).all()
        assert ((a.damping[:,j]>=kd*.8-1e-4)&(a.damping[:,j]<=kd*1.2+1e-4)).all()
        gains.append({'name':name,'kp':[float(a.stiffness[:,j].min()),float(a.stiffness[:,j].max())],
                      'kd':[float(a.damping[:,j].min()),float(a.damping[:,j].max())]})
    # No physical time passes during preview/forward writes.
    before=[a._delay_buffers['position']._step_count.clone() for a in wrappers]
    for _ in range(5):env.scene.write_data_to_sim()
    for a,b in zip(wrappers,before):torch.testing.assert_close(a._delay_buffers['position']._step_count,b)
    peak_torque=peak_power=0.0
    for step in range(args.steps):
      lag_before=[a._delay_buffers['position']._current_lags.clone() for a in wrappers]
      env._step_physics(torch.randn(env.num_envs,12,device=env.device)*.5)
      for a,b in zip(wrappers,lag_before):torch.testing.assert_close(a._delay_buffers['position']._current_lags,b)
      assert (tr.motor_torque.abs()<=112*tr.strength+1e-3).all()
      assert ((tr.motor_torque*tr.motor_velocity).abs()<=1250*tr.strength+1e-2).all()
      peak_torque=max(peak_torque,float(tr.motor_torque.abs().max()))
      peak_power=max(peak_power,float((tr.motor_torque*tr.motor_velocity).abs().max()))
      if step%10==9:
        # Reference resets keep this random-controller diagnostic bounded.
        rows=torch.arange(0,env.num_envs,2,device=env.device)
        untouched=tr.motor_torque[1::2].clone()
        ratio=tr.ratio.clone()
        env.reset(env_ids=rows)
        torch.testing.assert_close(tr.ratio,ratio)
        torch.testing.assert_close(tr.motor_torque[1::2],untouched)
        env.reset(env_ids=torch.arange(1,env.num_envs,2,device=env.device))
    if args.physics_profile == 'amp_r2_calibrated':
      check_calibrated_failures(env,ankle)
    report={'passed':True,'physical_steps':args.steps*env.cfg.decimation,'envs':env.num_envs,
      'simulation':simulation_parameters(env),'gains':gains,'transmission_draw_ranges':bounds,
      'peak_motor_torque_nm':peak_torque,'peak_motor_power_w':peak_power,
      'checks':['finite real physics','randomized gains','motor effort/power envelope',
        'no independent ankle joint motor-rating clamp','CAD qpos0 preserved',
        'randomized default position used as action offset',
        'real and differentiable observations agree under default-position DR',
        'fixed per-episode delays','kinematic writes do not advance actuators',
        'partial reset preserves other motor state','startup DR persists across reset']}
    if args.physics_profile == 'amp_r2_calibrated':
      report['calibration']=calibration_report
      report['checks'] += ['one-substep ankle failure latches and resets only its episode', 'first input evidence persists', 'nonfinite input aborts run']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
  finally:env.close()


def check_calibrated_failures(env, ankle):
  tr=ankle.transmission
  tracker=tr.fault_tracker
  env.reset(options={'motion_id':0,'frame_id':0})
  before=env.episode_id.clone()
  parameters=[(a.base_actuator, [getattr(a.base_actuator,k).clone()
                for k in ('motor_inertia','coulomb_Nm','viscous_Nms')]) for a in env.robot.actuators]
  inverse=tr.geometry.inverse_kinematics
  first={}
  def fail_once(q):
    motor,valid=inverse(q)
    if not first:
      first['q']=q[1,0].clone()
      valid[1,0]=False
    return motor,valid
  tr.geometry.inverse_kinematics=fail_once
  _,_,terminated,_,extras=env.step(torch.zeros(env.num_envs,12,device=env.device))
  tr.geometry.inverse_kinematics=inverse
  assert terminated[1] and extras['metrics']['ankle_failure'].sum()==1
  assert (env.episode_id-before).tolist()==[int(i==1) for i in range(env.num_envs)]
  torch.testing.assert_close(tracker.first['q'][1,0],first['q'])
  assert not tracker.pending.any() and tracker.count.sum()==1
  assert (env.diagnostics_dir/'first_ankle_fault.json').is_file()
  evidence=(env.diagnostics_dir/'first_ankle_fault.json').read_bytes()
  for a,values in parameters:
    for name,value in zip(('motor_inertia','coulomb_Nm','viscous_Nms'),values):
      torch.testing.assert_close(getattr(a,name),value)
  env._step_physics(torch.zeros(env.num_envs,12,device=env.device))
  assert (env.diagnostics_dir/'first_ankle_fault.json').read_bytes()==evidence
  # A masked nonfinite request still causes the control-boundary audit to abort.
  q=torch.zeros_like(tr.ratio)
  bad=q.clone();bad[2,1,0]=float('nan')
  tr.compute(q,q,bad)
  try:ankle.audit()
  except FloatingPointError:pass
  else:raise AssertionError('Nonfinite ankle input did not stop the simulation')


if __name__=='__main__':main()
