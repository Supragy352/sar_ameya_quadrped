"""Corrected Kutra URDF (v2): kutra_fc geometry + same joint-axis convention on every leg + real-material masses.
   .venv python: ~/Kutra/kutra_mujoco/.venv/bin/python make_urdf_v2.py
Inputs : out/kutra_fc/urdf/kutra_fc.urdf (joints, meshes), joints.json (link frames),
         out/solids_massprops.json (per-solid volume/area/COM/inertia, dumped from out/kutra.FCStd in FreeCAD)
Output : out/kutra_v2/{urdf/kutra.urdf, meshes/*.stl, mass_report.json}
Mass model per solid:
  printed PLA : rho*(f*V + (1-f)*shell), shell = min(area*wall, V)  (walls/top/bottom solid, rest at infill f);
                inertia = rho*f*I_solid + rho*(1-f)*wall*I_surface  (same split)
  servo body  : DS3218-class servo, SERVO_KG spread uniformly over its CAD solid
  608 bearing : BEARING_KG uniform"""
import json, math, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, trimesh

HERE = Path(__file__).parent
SRC, OUT = HERE / 'out/kutra_fc', HERE / 'out/kutra_v2'
PLA, INFILL, WALL = 1240.0, 0.50, 0.0012          # kg/m3, 50% rectilinear, 3 x 0.4 mm perimeters
SERVO_KG, BEARING_KG = 0.060, 0.012               # DS3218 (stand-in for DS2312), 608ZZ
GEAR = 56 / 32                                    # servo turns 1.75x the joint
SERVO_TORQUE, SERVO_SPEED, GEAR_EFF = 2.11, 7.48, 0.9   # N*m (21.5 kg*cm @6.8 V), rad/s (0.14 s/60deg @6.8 V)
EFFORT, VELOCITY = SERVO_TORQUE * GEAR * GEAR_EFF, SERVO_SPEED / GEAR
LIMIT = {'hip': 0.5236, 'shoulder': 1.5708, 'knee': 1.5708}   # placeholder joint ranges, unchanged
FOOT_R = 0.012
BASE_R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # urdf base = assembly (X, -Z, Y)
FORWARD, LEFT = np.array([0, -1, 0]), np.array([1, 0, 0])      # base frame; see URDF_V2_NOTES.md on naming

J = {j['name']: j for j in json.load(open(HERE / 'joints.json'))['joints']}
solids = json.load(open(HERE / 'out/solids_massprops.json'))
# true joint pivots: the child's big gear ring, concentric with the parent's bearing (dumped from out/kutra.FCStd).
# SolidWorks' <leg>_knee_cs sits 11-43 mm off the real knee axis; hips/shoulders are within 0.2 mm and are kept.
PIVOT = {n: np.array(v['pivot_m']) for n, v in json.load(open(HERE / 'out/joint_pivots.json')).items() if v['offset_mm'] > 1.0}


def link_frame(link, fixed=True):
    if link == 'base_link':
        return BASE_R, np.zeros(3)
    jt = next(j for j in J.values() if j['child'] == link)
    t = PIVOT.get(jt['name'], np.array(jt['origin_m'], float)) if fixed else np.array(jt['origin_m'], float)
    return np.array([jt['cs_x'], jt['cs_y'], jt['axis']], float).T, t


def kind(s):
    d = sorted(s['dims_mm'])
    if abs(s['V_mm3'] / 1000 - 32.5) < 0.5 and abs(d[0] - 20) < 1:      # 20 x 45 x 54 servo (rotated bbox in upper links)
        return 'servo'
    if abs(d[0] - 45.4) < 0.5 and abs(s['V_mm3'] / 1000 - 32.5) < 0.5:
        return 'servo'
    if abs(d[0] - 7.15) < 0.25 and abs(d[1] - 22.2) < 0.2:
        return 'bearing'
    return 'pla'


def props(s, density_override=None):
    """mass (kg), COM (m), inertia about COM (kg m^2), assembly frame."""
    V, A = s['V_mm3'] * 1e-9, s['A_mm2'] * 1e-6
    cv, ca = np.array(s['com_v_mm']) / 1000, np.array(s['com_a_mm']) / 1000
    Iv, Ia = np.array(s['I_v_mm5']) * 1e-15, np.array(s['I_a_mm4']) * 1e-12    # unit density / unit areal density
    k = density_override or kind(s)
    if k in ('servo', 'bearing') or isinstance(k, float):
        rho = k if isinstance(k, float) else (SERVO_KG if k == 'servo' else BEARING_KG) / V
        return rho * V, cv, rho * Iv
    if A * WALL >= V:                                   # thin part: printed solid
        return PLA * V, cv, PLA * Iv
    m1, m2 = PLA * INFILL * V, PLA * (1 - INFILL) * WALL * A
    m = m1 + m2; c = (m1 * cv + m2 * ca) / m
    I = PLA * INFILL * Iv + PLA * (1 - INFILL) * WALL * Ia
    for mi, ci in ((m1, cv), (m2, ca)):                 # parts' own COMs -> common COM
        d = ci - c; I = I + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return m, c, I


def link_of(group):
    if group.endswith('_pinion'):                       # pinion rides on the joint's parent link
        return J[group[:-len('_pinion')]]['parent']
    return group


def link_inertial(link, override=None, fixed=True):
    bodies = [props(s, override) for s in solids if link_of(s['group']) == link]
    m = sum(b[0] for b in bodies); c = sum(b[0] * b[1] for b in bodies) / m
    I = sum(b[2] + b[0] * ((b[1] - c) @ (b[1] - c) * np.eye(3) - np.outer(b[1] - c, b[1] - c)) for b in bodies)
    R, t = link_frame(link, fixed)
    return m, R.T @ (c - t), R.T @ I @ R, {k: sum(1 for s in solids if link_of(s['group']) == link and kind(s) == k) for k in ('servo', 'bearing', 'pla')}


tree = ET.parse(SRC / 'urdf/kutra_fc.urdf'); robot = tree.getroot(); robot.set('name', 'kutra')

# self-check: at 1000 kg/m3 solid, this must reproduce the FreeCAD-exported inertials (same frames, same solids)
for L in robot.findall('link'):
    m, c, I, _ = link_inertial(L.get('name'), 1000.0, fixed=False)
    old = L.find('inertial')
    assert abs(m - float(old.find('mass').get('value'))) < 1e-4 * m, L.get('name')
    assert np.allclose(c, [float(x) for x in old.find('origin').get('xyz').split()], atol=2e-5), L.get('name')
    assert abs(I[0, 0] - float(old.find('inertia').get('ixx'))) < 1e-3 * I[0, 0] + 1e-9, L.get('name')

report = {}
for L in robot.findall('link'):
    n = L.get('name'); m, c, I, counts = link_inertial(n)
    report[n] = {'mass_kg': round(m, 4), **counts}
    inr = L.find('inertial')
    inr.find('origin').set('xyz', ' '.join(f'{x:.6g}' for x in c))
    inr.find('mass').set('value', f'{m:.6g}')
    for a, (r, k) in zip(('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz'), ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        inr.find('inertia').set(a, f'{I[r, k]:.6g}')
    for mesh in L.iter('mesh'):
        mesh.set('filename', mesh.get('filename').replace('package://kutra_fc/', 'package://kutra_description/'))


# joint axes: every hip turns about +forward, every shoulder/knee about +left (world axes at q = 0)
def rot(rpy):
    r, p, y = rpy
    return (np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
            @ np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
            @ np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]]))


(OUT / 'meshes').mkdir(parents=True, exist_ok=True)
for f in (SRC / 'meshes').glob('*.stl'):                 # child meshes re-expressed in the moved frames
    link = f.stem; mesh = trimesh.load(f)
    if link != 'base_link':
        R, t_new = link_frame(link); t_old = link_frame(link, fixed=False)[1]
        mesh.apply_translation(-(R.T @ (t_new - t_old)))
    mesh.export(OUT / 'meshes' / f.name)
for jt in robot.findall('joint'):
    n = jt.get('name')
    if n in PIVOT:
        Rp, tp = link_frame(J[n]['parent']); jt.find('origin').set('xyz', ' '.join(f'{x:.6g}' for x in Rp.T @ (PIVOT[n] - tp)))

world = {'base_link': np.eye(3)}
flipped = []
for jt in robot.findall('joint'):                       # file order is parent-before-child
    n = jt.get('name'); R = world[jt.find('parent').get('link')] @ rot([float(x) for x in jt.find('origin').get('rpy').split()])
    world[jt.find('child').get('link')] = R
    ax = np.array([float(x) for x in jt.find('axis').get('xyz').split()])
    want = FORWARD if n.endswith('hip') else LEFT
    if (R @ ax) @ want < 0:
        jt.find('axis').set('xyz', ' '.join(f'{-x:.6g}' for x in ax)); flipped.append(n)
    assert abs((R @ ax) @ want) > 0.99, n
    lim = LIMIT[n.split('_')[1]]
    jt.find('limit').attrib.update(lower=f'{-lim}', upper=f'{lim}', effort=f'{EFFORT:.3g}', velocity=f'{VELOCITY:.3g}')
    ET.SubElement(jt, 'dynamics', damping='0.1', friction='0.05')

# feet: a fixed <LEG>_foot link with a sphere at the lower-leg tip (farthest mesh point from the knee axis origin)
for leg in ('FR', 'FL', 'BR', 'BL'):
    V = trimesh.load(OUT / f'meshes/{leg}_lower_link.stl').vertices
    r = np.linalg.norm(V, axis=1); tip = V[r > r.max() - 0.008].mean(0)
    f = ET.SubElement(robot, 'link', name=f'{leg}_foot')
    inr = ET.SubElement(f, 'inertial'); ET.SubElement(inr, 'mass', value='0.001')
    ET.SubElement(inr, 'inertia', ixx='1e-8', ixy='0', ixz='0', iyy='1e-8', iyz='0', izz='1e-8')
    col = ET.SubElement(f, 'collision'); ET.SubElement(ET.SubElement(col, 'geometry'), 'sphere', radius=str(FOOT_R))
    j = ET.SubElement(robot, 'joint', name=f'{leg}_foot_fixed', type='fixed')
    ET.SubElement(j, 'origin', xyz=' '.join(f'{x:.6g}' for x in tip), rpy='0 0 0')
    ET.SubElement(j, 'parent', link=f'{leg}_lower_link'); ET.SubElement(j, 'child', link=f'{leg}_foot')

(OUT / 'urdf').mkdir(parents=True, exist_ok=True)
ET.indent(robot)
head = (f'<!-- Kutra v2, generated by freecad_export/make_urdf_v2.py. Axes: +q hip = about forward (-y), +q shoulder/knee = about +x, '
        f'same on all legs (flipped: {" ".join(flipped)}). Mass: PLA {PLA:.0f} kg/m3, {INFILL:.0%} infill, {WALL*1000} mm walls; '
        f'servos {SERVO_KG*1000:.0f} g (DS3218 stand-in), 608 bearings {BEARING_KG*1000:.0f} g. '
        f'Limits: effort {EFFORT:.2f} N*m, velocity {VELOCITY:.2f} rad/s = servo x {GEAR:.2f} gearing. -->\n')
xml = ET.tostring(robot, encoding='unicode')
(OUT / 'urdf/kutra.urdf').write_text('<?xml version="1.0"?>\n' + head + xml + '\n')
total = sum(v['mass_kg'] for v in report.values())
json.dump({'pla_density': PLA, 'infill': INFILL, 'wall_m': WALL, 'servo_kg': SERVO_KG, 'bearing_kg': BEARING_KG,
           'effort_Nm': EFFORT, 'velocity_rad_s': VELOCITY, 'flipped_axes': flipped, 'links': report, 'total_kg': round(total, 3)},
          open(OUT / 'mass_report.json', 'w'), indent=1)
print('flipped', flipped); print('total kg', round(total, 3))
for k, v in report.items(): print(f'  {k:15s} {v}')
