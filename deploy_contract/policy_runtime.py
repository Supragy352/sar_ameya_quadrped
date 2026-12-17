"""ROS-free policy runtime: rebuilds the training observation and runs the exported MLP.
Must stay in step with kutra_mujoco/env.py (obs() and reference()); test_parity.py checks it."""
import json
import numpy as np
from pathlib import Path


class Policy:
    def __init__(self, folder):
        folder = Path(folder)
        c = json.load(open(folder / 'policy.json'))
        w = np.load(folder / 'policy.npz')
        self.c = c
        self.p = [w[f'p{i}'] for i in range(len([k for k in w.files if k.startswith('p')]))]
        self.mu, self.var = w['obs_mu'], w['obs_var']
        self.joints = c['joints']
        self.q0 = np.array(c['q0'])
        self.jinv = np.array(c['jinv'])
        g = c['gait']
        self.freq, self.stride, self.lift, self.offs = g['freq'], g['stride'], g['lift'], np.array(g['offsets'])
        self.dt, self.scale = c['dt'], c['action_scale']
        self.reset()

    def reset(self):
        self.phase = 0.0
        self.last = np.zeros(len(self.q0))

    def reference(self, cmd=None):
        """Open-loop trot joint targets (12,) for the current phase."""
        stride = self.stride * (cmd / self.c['cmd_max'] if self.c['cmd_in_obs'] and cmd is not None else 1.0)
        ph = ((self.phase + self.offs) % (2 * np.pi)) / (2 * np.pi)
        swing = ph < 0.5
        s = (ph % 0.5) * 2
        y = np.where(swing, stride / 2 * np.cos(np.pi * s), -stride / 2 * np.cos(np.pi * s))
        z = np.where(swing, self.lift * np.sin(np.pi * s), 0.0)
        dq = np.einsum('lij,lj->li', self.jinv, np.stack([y, z], -1))
        out = self.q0.reshape(4, 3).copy()
        out[:, 1:] += dq
        return out.ravel()

    def observation(self, quat_wxyz, base_z, lin_vel_body, ang_vel_body, q, qd, cmd=0.0):
        w, x, y, z = quat_wxyz
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        o = [R[2, :], R[:2, 1], lin_vel_body, np.asarray(ang_vel_body) * 0.25, np.asarray(q) - self.q0,
             np.asarray(qd) * 0.05, self.last, [np.sin(self.phase), np.cos(self.phase)], [base_z * 10]]
        if self.c['cmd_in_obs']:
            o.append([cmd])
        return np.concatenate(o).astype(np.float32)

    def act(self, obs):
        x = np.clip((obs - self.mu) / np.sqrt(self.var + 1e-5), -5, 5).astype(np.float32)
        for i in range(0, len(self.p) - 2, 2):
            x = np.tanh(x @ self.p[i] + self.p[i + 1])
        return x @ self.p[-2] + self.p[-1]

    def step(self, obs, cmd=0.0):
        """One 50 Hz control tick: returns joint position targets and advances the gait phase."""
        a = np.clip(self.act(obs), -1, 1)
        target = self.reference(cmd) + self.scale * a
        self.last = a
        self.phase = (self.phase + 2 * np.pi * self.freq * self.dt) % (2 * np.pi)
        return target
