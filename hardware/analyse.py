"""Analyse a hardware run or its rehearsal: stitch the windows, score STM memory for each readout, and compare
with the prediction from exact probabilities plus analytic shot noise (hardware/run_noisy.py).

    python -m hardware.analyse results/hardware_runs/<run folder> [--compare clean|noisy]
"""
import argparse
import glob
import os

import numpy as np
from eigenkit.reservoir import stitch_windows

from hardware import circuits as hc
from hardware import noisy as hn
from weakqrc import RESULTS, read_json
from weakqrc import tasks as bm

READOUTS = tuple(ba for ba, _ in hc.READOUTS)
LABEL = {"dephasing": "plain", "amplitude_damping": "damping", "reset_y": "tilt"}


def stitched(folder, readout, T=1000):
    """(T, 30) features: settings Z, X, Y, each [4 single + 6 pair click rates]; windows stitched as in noisy.py."""
    blocks = []
    for b in ("Z", "X", "Y"):
        win = []
        for f in sorted(glob.glob(os.path.join(folder, "circuit*.npz"))):
            d = np.load(f)
            if str(d["readout"]) == readout and str(d["setting"]) == b:
                win.append((int(str(d["start"])), d["X"]))
        win.sort(key=lambda w: w[0])
        assert win, f"missing windows for {readout}, setting {b}"
        blocks.append(stitch_windows([X for _, X in win], [s0 for s0, _ in win], T, hn.WASH))
    return np.concatenate(blocks, axis=1)


def memory(X, task="stm"):
    """Test memory capacity (the sum of max(0, R^2) over the delays) of the features ``X``."""
    _, Y = bm.load_task(task)
    return float(np.clip(bm.readout_r2(X, Y), 0, None).sum())


def predicted(readout, seed, kind, draws=5, task="stm", tag=""):
    """(mean, s.d.) over ``draws`` shot-noise draws at 1e4 shots of the test memory of a saved prediction
    (results/hardware_noisy/, ``kind`` 'noisy' or 'clean')."""
    X = np.load(os.path.join(RESULTS, "hardware_noisy", f"{task}_{readout}_tau3_seed{seed}_{kind}{tag}.npz"))["X"]
    v = [memory(bm.shot_noise(X, 10 ** 4, np.random.default_rng(7000 * seed + k)), task) for k in range(draws)]
    return np.mean(v), np.std(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--compare", choices=("clean", "noisy"), default=None)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--tag", default="", help="device tag of the prediction files, e.g. _ibm_marrakesh_<date>_<layout>")
    a = ap.parse_args()
    man = read_json(os.path.join(a.folder, "manifest.json"))
    print(f"{a.folder}: layout {man['layout']}, {man['shots']} shots, schedule {man.get('schedule', 'none')}")
    cal = {}
    for f in glob.glob(os.path.join(a.folder, "circuit*.npz")):
        d = np.load(f)
        if str(d["readout"]) == "calibration":
            cal[int(str(d["prepared"]))] = d["bits"].mean(0)
    if cal:
        print("readout calibration, read bits (s0, a1, a3, a5):  P(1 | prepared 0) =", np.round(cal[0], 4),
              "  P(0 | prepared 1) =", np.round(1 - cal[1], 4))
    elif man.get("readout_errors"):
        e = np.array(man["readout_errors"])
        print("readout calibration, read bits (s0, a1, a3, a5):  P(1 | prepared 0) =", np.round(e[:, 0], 4),
              "  P(0 | prepared 1) =", np.round(e[:, 1], 4))
    note = f"   (prediction: exact '{a.compare}' probabilities + analytic shot noise, 5 draws)" if a.compare else ""
    print("STM memory capacity at 1e4 shots" + note)
    for r in READOUTS:
        m = memory(stitched(a.folder, r))
        line = f"  {LABEL[r]:8s} sampled {m:.3f}"
        if a.compare:
            pm, ps = predicted(r, a.seed, a.compare, tag=a.tag)
            line += f"    predicted {pm:.3f} +- {ps:.3f}"
        print(line)
