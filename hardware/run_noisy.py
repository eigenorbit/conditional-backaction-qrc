"""Noisy (Heron r2) vs noiseless simulation of the hardware circuit, for choosing the hardware task.

For each task (STM, Santa Fe), readout (plain, damping, tilt pi/2) and reservoir instance (1-5, and
12, the hardware instance), at tau = 3 (3 Trotter steps), the read strength theta is the one chosen on
validation at 1e4 shots in the hardware-like check (experiment ``chain``: chain couplings, read qubits
0, 1, 3, 5).  Features are saved to results/hardware_noisy/ and scored by ``report``.

    python -m hardware.run_noisy --run [--workers 16] [--seeds 12]
    python -m hardware.run_noisy --report

A device on a given day, from its calibration file (hardware/device.py), noisy runs only, on the layout chosen by
run_hardware.best_layout or a given one; the files are tagged with the device, date and layout:

    python -m hardware.run_noisy --run --calibration data/calibrations/<file>.csv --tasks stm --seeds 12 \\
        [--layout q0,...,q8]
"""
import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from hardware import circuits as hc  # noqa: E402
from weakqrc import RESULTS  # noqa: E402

OUT = os.path.join(RESULTS, "hardware_noisy")
TASKS = ("stm", "santafe")
READOUTS = hc.READOUTS
TAUS = (3.0,)
SEEDS = (1, 2, 3, 4, 5)
CAL = None          # (calibration CSV, layout) for a device run


def chosen_theta(task, ba, phi, tau):
    """theta chosen on validation (1e4 shots) in the experiment ``chain``, read qubits 0, 1, 3, 5."""
    from weakqrc import campaign as C
    metric = {"stm": "cap", "santafe": "r2meanraw"}[task]
    w = dict(back_action=ba, tau=tau, monitored=[0, 1, 3, 5])
    if phi is not None:
        w["phi"] = phi
    V = C.table("chain", f"{task}|10000|{metric}|val", ("theta",), w)
    return max(V, key=lambda q: V[q][0])[0]


def configs():
    """Every configuration to predict: task, readout, tau, seed, with and without the device noise (with only, on a
    day's calibration)."""
    out = []
    for task in TASKS:
        for ba, phi in READOUTS:
            for tau in TAUS:
                th = chosen_theta(task, ba, phi, tau)
                for s in SEEDS:
                    for noisy in ((True,) if CAL else (True, False)):
                        c = dict(task=task, back_action=ba, phi=phi, tau=tau, theta=th, seed=s, noisy=noisy)
                        if CAL:
                            c.update(calibration=CAL[0], layout=list(CAL[1]))
                        out.append(c)
    return out


def device_tag(c):
    """'' for the default FakeKingston model, else '<device>_<date>_<layout>'."""
    if not c.get("calibration"):
        return ""
    import re
    base = os.path.basename(c["calibration"])
    name = re.match(r"(ibm_[a-z]+)_calibrations", base).group(1)
    date = re.search(r"(\d{4}-\d{2}-\d{2})", base).group(1)
    return f"_{name}_{date}_{'-'.join(map(str, c['layout']))}"


def path(c):
    """The file of the prediction of configuration ``c``."""
    return os.path.join(OUT, f"{c['task']}_{c['back_action']}_tau{c['tau']:g}_seed{c['seed']}_"
                             f"{'noisy' if c['noisy'] else 'clean'}{device_tag(c)}.npz")


def run_one(c):
    """The prediction of one configuration, saved with the package versions and the digest of every compiled
    circuit (the compilation, and with it the noisy prediction, changes with the version of Qiskit)."""
    import json

    from eigenkit.reservoir import stitch_windows

    from hardware import noisy as hn
    from weakqrc import tasks as bm
    p = path(c)
    if os.path.exists(p):
        return p
    s, _ = bm.load_task(c["task"])
    backend = None
    if c.get("calibration"):
        from hardware import device
        backend = device.from_calibration_csv(c["calibration"])
    preds, starts = hn.predict(s, c["seed"], c["tau"], int(round(c["tau"])), c["theta"], c["back_action"],
                               phi=c["phi"], noisy=c["noisy"], backend=backend, layout=c.get("layout"))
    X = stitch_windows([q.features for q in preds], starts, len(s), hn.WASH)
    meta = dict(versions=preds[0].versions, circuits=[q.circuits for q in preds], starts=starts)
    np.savez(p, X=X, meta=json.dumps(meta), **{k: v for k, v in c.items() if v is not None})
    return p


def report(shots=10 ** 4, reps=3):
    """Print the test and validation scores of every saved prediction, exact and at ``shots`` shots (mean of
    ``reps`` draws)."""
    from weakqrc import tasks as bm
    res = {}
    for c in configs():
        if not os.path.exists(path(c)):
            continue
        X = np.load(path(c))["X"]
        _, Y = bm.load_task(c["task"])
        for Ns in (None, shots):
            draws = [bm.shot_noise(X, Ns, np.random.default_rng(1000 * c["seed"] + k))
                     for k in range(1 if Ns is None else reps)]
            fits = [bm.fit(x, Y) for x in draws]
            te = np.mean([f.test_r2 for f in fits], 0)
            val = np.mean([f.val_r2 for f in fits], 0)
            floored = np.clip(te, 0, None)
            score = float(floored.sum()) if c["task"] == "stm" else float(floored.mean())
            key = (c["task"], c["back_action"], c["noisy"], Ns, c["tau"])
            res.setdefault(key, []).append((score, float(np.mean(val))))
    for task in TASKS:
        print(f"\n{task}: test score (validation-chosen tau in brackets), mean +- s.e.m. over instances")
        for noisy in (False, True):
            for Ns in (None, shots):
                row = []
                for ba, _ in READOUTS:
                    opts = {tau: np.array(res.get((task, ba, noisy, Ns, tau), [])) for tau in TAUS}
                    opts = {t: v for t, v in opts.items() if len(v)}
                    if not opts:
                        row.append("   (missing)")
                        continue
                    tau = max(opts, key=lambda t: opts[t][:, 1].mean())
                    v = opts[tau][:, 0]
                    row.append(f"{v.mean():6.3f} +- {v.std() / np.sqrt(len(v)):.3f} (tau {tau:g})")
                print(f"  {'Heron noise' if noisy else 'no noise   '}  {'exact' if Ns is None else f'{Ns:.0e}':5s}   "
                      + "   ".join(f"{ba[:7]:7s} {r}" for (ba, _), r in zip(READOUTS, row)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", default=None, help="comma-separated instances (default 1..5; 12 is the hardware one)")
    ap.add_argument("--tasks", default=None, help="comma-separated tasks (default stm,santafe)")
    ap.add_argument("--calibration", default=None, help="device calibration CSV (hardware/device.py)")
    ap.add_argument("--layout", default=None,
                    help="comma-separated physical qubits s0..s5, a1, a3, a5 (default: best_layout)")
    a = ap.parse_args()
    if a.seeds:
        SEEDS = tuple(int(x) for x in a.seeds.split(","))
    if a.tasks:
        TASKS = tuple(a.tasks.split(","))
    if a.calibration:
        from hardware import device
        from hardware import run_hardware as rh
        if a.layout:
            lay = [int(x) for x in a.layout.split(",")]
        else:
            lay = rh.best_layout(device.from_calibration_csv(a.calibration))
        CAL = (a.calibration, lay)
        print(f"device model {os.path.basename(a.calibration)}, layout {lay}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    if a.run:
        from multiprocessing import get_context
        cs = sorted(configs(), key=lambda c: (c["seed"], -c["tau"], not c["noisy"]))   # one full instance at a time
        todo = [c for c in cs if not os.path.exists(path(c))]
        print(f"{len(todo)} of {len(cs)} configurations to run", flush=True)
        with get_context("spawn").Pool(a.workers) as pool:
            for k, p in enumerate(pool.imap_unordered(run_one, todo)):
                print(f"  {k + 1}/{len(todo)} {os.path.basename(p)}", flush=True)
    if a.report:
        report()
