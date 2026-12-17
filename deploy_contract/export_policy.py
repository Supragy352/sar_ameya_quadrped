"""Trained policy -> plain files the ROS/Gazebo policy node reads (no pickle, no training code).
   python export_policy.py [models/policy_best.pkl] [out_dir]
Writes <out>/policy.npz (MLP weights + observation normaliser) and <out>/policy.json (the contract:
joint order, stance, gains, gait, observation layout)."""
import sys, json, pickle, numpy as np, mujoco
from pathlib import Path
import env as E

ROOT = Path(__file__).parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'models/policy_best.pkl'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT/'export'
out.mkdir(parents=True, exist_ok=True)

ag = pickle.load(open(src, 'rb'))['agent']
W = {f'p{i}': p for i, p in enumerate(ag.pi.p)}
np.savez(out/'policy.npz', obs_mu=ag.mu.astype(np.float32), obs_var=ag.var.astype(np.float32), **W)

m = mujoco.MjModel.from_xml_path(str(ROOT/'models/kutra.xml'))
s = json.load(open(ROOT/'models/stance.json'))
names = [f'{l}_{j}' for l in E.LEGS for j in ('hip', 'shoulder', 'knee')]
a0 = m.actuator(names[0])
contract = {
    'joints': names,
    'q0': [float(x) for l in E.LEGS for x in s['stance'][l]],
    'base_z': s['base_z'],
    'jinv': [s['jinv'][l] for l in E.LEGS],
    'kp': float(a0.gainprm[0]), 'kv': float(-a0.biasprm[2]), 'max_torque': float(a0.forcerange[1]),
    'dt': E.DT, 'action_scale': 0.25,
    'gait': {'freq': E.FREQ, 'stride': E.STRIDE, 'lift': E.LIFT, 'offsets': E.OFFS.tolist()},
    'obs_dim': E.OBS, 'act_dim': E.ACT,
    'cmd_in_obs': getattr(E, 'CMD_IN_OBS', False), 'cmd_max': getattr(E, 'CMD_MAX', 0.35),
    'forward_axis': getattr(E, 'FORWARD_AXIS', '-y'),  # base-frame axis the policy walks along
    'hidden': [p.shape[1] for p in ag.pi.p[0::2]][:-1],
}
json.dump(contract, open(out/'policy.json', 'w'), indent=1)
print('wrote', out/'policy.npz', out/'policy.json')
