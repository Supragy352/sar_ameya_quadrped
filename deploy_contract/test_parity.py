"""Checks the ROS policy runtime (exported npz + policy_runtime.py) against the training env, step by step.
   python test_parity.py <export_dir>"""
import sys, pickle, numpy as np
from pathlib import Path
from env import VecDog
sys.path.insert(0, str(Path(__file__).parents[1] / 'freecad_export/ros2_ws/src/kutra_gazebo/kutra_gazebo'))
from policy_runtime import Policy

pol = Policy(sys.argv[1])
ag = pickle.load(open(Path(__file__).parent / 'models/policy_best.pkl', 'rb'))['agent']
env = VecDog(1, seed=0, randomize=False)
o = env.obs()
for t in range(300):
    d = env.d[0]
    _, _, R, vb = env.state()
    mine = pol.observation(d.qpos[3:7], d.qpos[2], vb[0], d.qvel[3:6], d.qpos[env.qa], d.qvel[env.va], env.cmd)
    assert np.allclose(mine, o[0], atol=1e-5), (t, np.abs(mine - o[0]).max())
    target = pol.step(mine, env.cmd)
    a = np.clip(ag.act(o), -1, 1)
    assert np.allclose(target, env.reference()[0] + 0.25 * a[0], atol=1e-5), t
    o, _, fell, _, _, _ = env.step(a)
    assert not fell.any(), t
print('parity OK: 300 steps, obs and targets match, no fall; x,y =', np.round(env.d[0].qpos[:2], 3))
