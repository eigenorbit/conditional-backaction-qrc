"""Shot bootstrap of a device run from its raw click bits (hardware/fetch_bits.py): every resample redraws the
shots of each circuit with replacement (a shot is one run of the whole window, so it is resampled as a whole:
``WeakReadout.bootstrap_frequencies``), rebuilds the click rates, stitches the windows and scores STM memory.  The
spread is the shot-noise uncertainty of that run's result; it does not include run-to-run changes of the device.
A resample adds a second round of shot noise, so resampled memories sit below the observed one; the intervals are
therefore centred on the observed value.  Saved to <run>/bootstrap.json.

    python -m hardware.bootstrap results/hardware_runs/<run folder> [--resamples 300]
"""
import argparse
import glob
import os

import numpy as np
from eigenkit.reservoir import stitch_windows

from hardware import circuits as hc
from hardware import noisy as hn
from hardware.fetch_bits import decode
from weakqrc import read_json, write_json
from weakqrc import tasks as bm

READOUTS = tuple(ba for ba, _ in hc.READOUTS)


def _load(run):
    """{circuit index: (key, clicks of shape (shots, steps, 4): s0, a1, a3, a5)}."""
    keys = read_json(os.path.join(run, "manifest.json"))["circuits"]
    out = {}
    for f in sorted(glob.glob(os.path.join(run, "bits", "circuit*.npz"))):
        i = int(os.path.basename(f)[7:9])
        d = np.load(f)
        if "bits" not in d:
            continue
        out[i] = (keys[i], decode(d["bits"]).transpose(1, 0, 2).astype(np.uint8))
    return out


def _stitched(features, circuits, readout, T=1000):
    """(T, 30): settings Z, X, Y, each the windows of ``readout`` stitched."""
    blocks = []
    for b in ("Z", "X", "Y"):
        win = sorted((int(key["start"]), i) for i, (key, _) in circuits.items()
                     if key["readout"] == readout and key["setting"] == b)
        blocks.append(stitch_windows([features[i] for _, i in win], [s0 for s0, _ in win], T, hn.WASH))
    return np.concatenate(blocks, axis=1)


def shot_bootstrap(run, resamples=300, seed=0):
    """({readout: memory of the run}, {readout: array of bootstrap memories}).  Each resample draws the shots of
    every circuit in turn, in the order of the circuits, from one generator."""
    circuits = _load(run)
    if not circuits:
        raise FileNotFoundError(f"no bits in {run}/bits: run python -m hardware.fetch_bits {run}")
    _, Y = bm.load_task("stm")
    mem = lambda X: float(np.clip(bm.readout_r2(X, Y), 0, None).sum())
    one = hc.readout(np.pi / 2, "dephasing", settings=("Z",))      # only the read qubits matter for the rates
    full_f = {i: one.click_frequencies(c[None], hc.N) for i, (_, c) in circuits.items()}
    full = {r: mem(_stitched(full_f, circuits, r)) for r in READOUTS}
    rng = np.random.default_rng(seed)
    boots = {r: [] for r in READOUTS}
    for _ in range(resamples):
        f = {i: one.bootstrap_frequencies(c[None], hc.N, 1, rng)[0] for i, (_, c) in circuits.items()}
        for r in READOUTS:
            boots[r].append(mem(_stitched(f, circuits, r)))
    return full, {r: np.array(v) for r, v in boots.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--resamples", type=int, default=300)
    ap.add_argument("--out", default=None, help="where to save (default <run>/bootstrap.json)")
    a = ap.parse_args()
    full, boots = shot_bootstrap(a.run, a.resamples)
    write_json(a.out or os.path.join(a.run, "bootstrap.json"),
               {"resamples": a.resamples, "full": full, "boots": {k: v.tolist() for k, v in boots.items()}})
    lab = {"dephasing": "phase damping", "amplitude_damping": "amplitude damping", "reset_y": "tilted reset"}
    # A resample adds a second round of shot noise, so the resampled memories sit below the observed one (memory falls
    # with noise).  The spread is the shot-noise uncertainty; the intervals are centred on the observed value.
    print(f"STM memory, shot-noise uncertainty from {a.resamples} resamples "
          "(95% intervals centred on the observed value)")
    for r in READOUTS:
        lo, hi = np.percentile(boots[r] - boots[r].mean(), [2.5, 97.5])
        print(f"  {lab[r]:18s} {full[r]:.3f}  s.d. {boots[r].std(ddof=1):.3f}  [{full[r] + lo:.3f}, {full[r] + hi:.3f}]"
              f"   (resampled mean {boots[r].mean():.3f})")
    for x, y in (("reset_y", "amplitude_damping"), ("reset_y", "dephasing")):
        d, obs = boots[x] - boots[y], full[x] - full[y]
        lo, hi = np.percentile(d - d.mean(), [2.5, 97.5])
        print(f"  {lab[x]} minus {lab[y]}: {obs:+.3f}  s.d. {d.std(ddof=1):.3f}  [{obs + lo:+.3f}, {obs + hi:+.3f}],"
              f" resamples > 0: {(d > 0).mean():.3f}")
