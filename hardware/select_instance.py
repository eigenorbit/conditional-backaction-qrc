"""Choose the reservoir instance for the hardware run, without looking at test rows.

1. Candidates: chain instances (seeds 1..60) with no weak link, |J_{i,i+1}| >= 0.1 on every bond (a weak
   link cuts the chain: instance 4 of the noisy simulation, J_01 = 0.008, failed for every readout).
2. Score: the hardware-like model in weakqrc.reservoir (Trotterised chain, tau = 3 with 3 Trotter steps,
   read qubits 0, 1, 3, 5), STM at 1e4 shots, VALIDATION memory, for the plain, damping and tilted readouts at
   the read strength chosen on validation in the hardware-like check (experiment ``chain``).
3. Pick the instance with the best validation memory of the tilt; report its margin over damping.

With --test, after the run: the TEST memory of every candidate, to show that the chosen (most favourable)
instance is not the only one where the tilted reset wins (results/hardware_candidates_test.json).

    python -m hardware.select_instance [--workers 8] [--test]
"""
import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from hardware import circuits as hc  # noqa: E402
from weakqrc import RESULTS, read_json, write_json  # noqa: E402

READOUTS = hc.READOUTS
OUT = os.path.join(RESULTS, "hardware_instances.json")


def candidates(seeds=range(1, 61), jmin=0.1):
    """The seeds among ``seeds`` whose chain couplings all have |J| >= ``jmin``."""
    from weakqrc import reservoir as aq
    out = []
    for s in seeds:
        J = aq.ising_params(6, s, "chain")["J"]
        if min(abs(v) for v in J.values()) >= jmin:
            out.append(s)
    return out


def _features(seed, ba, phi, theta, s):
    """Exact features of the hardware-like model of candidate ``seed`` with one readout, for the input ``s``."""
    from weakqrc import reservoir as aq
    res = aq.trotter(6, 3.0, 3, seed, "chain")
    return aq.WeakReadoutReservoir(res, theta, ba, phi=phi, monitored=hc.MONITORED).features(s)


def _test_memory(args):
    """(test memory at 1e4 shots, mean of 3 draws; exact-feature test memory) of one candidate and readout."""
    seed, ba, phi, theta = args
    from weakqrc import tasks as bm
    s, Y = bm.load_task("stm")
    X = _features(seed, ba, phi, theta, s)

    def mem(x):
        return float(np.clip(bm.readout_r2(x, Y), 0, None).sum())

    noisy = [mem(bm.shot_noise(X, 10 ** 4, np.random.default_rng(1000 * seed + k))) for k in range(3)]
    return float(np.mean(noisy)), mem(X)


def _val_memory(args):
    """Validation memory at 1e4 shots (mean of 3 draws) of one candidate and readout."""
    seed, ba, phi, theta = args
    from weakqrc import tasks as bm
    s, Y = bm.load_task("stm")
    X = _features(seed, ba, phi, theta, s)
    vals = []
    for k in range(3):
        x = bm.shot_noise(X, 10 ** 4, np.random.default_rng(1000 * seed + k))
        r2 = bm.val_r2(x, Y)
        vals.append(float(np.clip(r2, 0, None).sum()))
    return float(np.mean(vals))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test", action="store_true", help="test memory of every candidate (after the run)")
    a = ap.parse_args()
    if a.test:
        from multiprocessing import get_context
        from hardware import run_noisy as rn
        cand = read_json(OUT)["candidates"]
        jobs = [(s, ba, phi, rn.chosen_theta("stm", ba, phi, 3.0)) for s in cand for ba, phi in READOUTS]
        with get_context("spawn").Pool(a.workers) as pool:
            res = pool.map(_test_memory, jobs)
        table = {}
        for (s, ba, *_), (te, ex) in zip(jobs, res):
            table.setdefault(str(s), {})[ba] = dict(test=te, exact=ex)
        write_json(os.path.join(RESULTS, "hardware_candidates_test.json"), table, indent=1)
        d = np.array([t["reset_y"]["test"] - t["amplitude_damping"]["test"] for t in table.values()])
        print(f"tilted reset minus amplitude damping, test memory at 1e4 shots: wins {(d > 0).sum()}/{len(d)}, "
              f"mean {d.mean():+.3f}, smallest {d.min():+.3f}, largest {d.max():+.3f}")
        raise SystemExit
    from hardware import run_noisy as rn
    theta = {ba: rn.chosen_theta("stm", ba, phi, 3.0) for ba, phi in READOUTS}
    cand = candidates()
    print(f"{len(cand)} candidate instances with every |J| >= 0.1: {cand}", flush=True)
    jobs = [(s, ba, phi, theta[ba]) for s in cand for ba, phi in READOUTS]
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_val_memory, jobs)
    table = {}
    for (s, ba, *_), v in zip(jobs, res):
        table.setdefault(s, {})[ba] = v
    ranked = sorted(table, key=lambda s: -table[s]["reset_y"])
    print("validation memory at 1e4 shots (STM):   plain / damping / tilt   (tilt - damping)")
    for s in ranked:
        t = table[s]
        print(f"  seed {s:3d}: {t['dephasing']:.3f} / {t['amplitude_damping']:.3f} / {t['reset_y']:.3f}   "
              f"({t['reset_y'] - t['amplitude_damping']:+.3f})")
    write_json(OUT, {"theta": theta, "candidates": cand, "validation": {str(k): v for k, v in table.items()},
                     "chosen": ranked[0]}, indent=1)
    print(f"chosen instance: seed {ranked[0]}", flush=True)
