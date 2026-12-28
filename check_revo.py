"""Re-run the published Revo3 controller in the upstream MuJoCo scene."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np


def simulate(m, offset):
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    d.joint("ball_joint").qpos[:3] += offset
    ball = m.body("ball").id
    sphere, floor = m.geom("ball_geom").id, m.geom("floor").id
    velocity = np.zeros(6)
    turns = np.zeros(3)
    steps = round(20 / m.opt.timestep)
    gaps, lowest, on_floor = 0, np.inf, False
    # Same 21 bytes and int64 powers as upstream minimal.py (MIT, Lixin Xu).
    weights = np.array(list(b"8go.7,;GG[LI)|W^U{+ip"), np.int64) ** np.c_[15:18]
    first_contact = None
    for i in range(steps):
        t = 8 * d.time
        d.ctrl = 0.5 + [3, np.sin(t), np.cos(t)] @ weights * 3e-20
        mj.mj_step(m, d)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, ball, velocity, 0)
        turns += velocity[:3] * (m.opt.timestep / (2 * np.pi))
        pairs = d.contact.geom
        if sphere not in pairs:
            gaps += 1
        elif first_contact is None:
            first_contact = i
        if floor in pairs:
            on_floor |= any(sphere in pair and floor in pair for pair in pairs)
        lowest = min(lowest, float(d.xpos[ball, 2]))
    return {
        "offset_mm": (offset * 1000).tolist(),
        "turns_xyz": turns.tolist(),
        "first_contact_step": first_contact,
        "no_contact_steps": gaps,
        "steps": steps,
        "min_z_m": lowest,
        "kept": bool(not on_floor and lowest > 0),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=root.parent / "revo3-heuristic-learning")
    args = parser.parse_args()
    model = mj.MjModel.from_xml_path(str(args.repo / "revo3_ball_scene.xml"))
    offsets = np.random.default_rng(42).uniform(-0.003, 0.003, (10, 3))
    result = {
        "mujoco": mj.__version__,
        "timestep": model.opt.timestep,
        "seed": 42,
        "nominal": simulate(model, np.zeros(3)),
        "perturbed": [simulate(model, delta) for delta in offsets],
    }
    (root / "results").mkdir(exist_ok=True)
    (root / "results/revo.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["nominal"])
    print("Kept:", sum(v["kept"] for v in result["perturbed"]), "/ 10")
