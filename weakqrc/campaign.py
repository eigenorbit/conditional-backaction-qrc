"""Every experiment behind the paper notebook, run in parallel and cached in results/.

An experiment is a list of *units* (one configuration each: reservoir, readout, read strength,
instance, ...).  Every unit stores, for each task and shot budget, the test R^2 of *every* target
(12 delays for STM, 1 for NARMA, 6 horizons for Santa Fe and respiration) and the validation R^2,
averaged over shot-noise draws; ``value`` turns them into the reported scores.  Operating points
(theta, tau, phi) are always chosen on the validation rows.  Figure numbers are the paper's.

    readouts              analog Ising reservoir (6 qubits), every single-qubit readout, theta x tau
                          grid, STM / NARMA / Santa Fe                          (Fig. 2, Table 1, Fig. A1)
    readouts_respiration  the same readouts on the respiration series           (Fig. A1)
    fixed_gate            control: the same R_y(phi) after every read, click or not   (Figs. 2, A1)
    size                  registers of 4, 5, 7, 8 qubits (6 is ``readouts``)    (Fig. A2)
    circuits              gate-based reservoirs: random G3 circuits and the Trotterised Ising circuit
                                                                                (Fig. 3)
    circuits_tau3         the analog Ising reservoir and its Trotter circuit at tau = 3   (Fig. 3)
    circuits_deep         random circuits with 1000 and 2000 gates per input    (Fig. 3)
    chain                 hardware-like nearest-neighbour chain, all or 4 read qubits
                                                                                (hardware/)

Earlier analyses that the paper does not use, kept with their cached results:

    descriptors           Pauli spreading and non-unitality of each readout channel
    circuits_fixed_gate   the fixed-gate control on random circuits
    circuits_axis         tilt about y vs x on gate-based reservoirs
    per_basis             each measurement basis alone, tilt about y vs x
    gate_noise            device noise after every gate (Trotter, G3 60 gates)
    gate_noise_depth      amplitude damping after every gate, G3 20-1000 gates

plus six derived tables: the classical ESN baseline (``esn_table``, Figs. 2, A1), the purity of the
memory qubits along a run (``purity_trace``, Fig. 2) and in each measurement setting
(``purity_by_setting``), the mixing of each reservoir unitary (``reservoir_mixing``), the headline
operating points simulated shot by shot (``sampled_check``, App. D), and those points re-scored with
purged training and validation rows (``gap_check``).

    python -m weakqrc.campaign --list
    python -m weakqrc.campaign --run readouts,fixed_gate --workers 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from weakqrc import RESULTS, read_json, write_json  # noqa: E402
from weakqrc import reservoir as aq  # noqa: E402
from weakqrc import tasks as bm  # noqa: E402

OUT = RESULTS
PI = float(np.pi)
SEEDS = list(range(1, 11))
THETAS = [float(t) for t in np.linspace(0.0, np.pi, 9)[1:]]     # pi/8 ... pi
TAUS = (1.0, 3.0, 10.0, 30.0, 100.0)
SHOTS = [None, 10 ** 4, 10 ** 5, 10 ** 6]
MORE_SHOTS = SHOTS + [10 ** 7, 10 ** 8]
NOISES = ["amplitude_damping", "depolarizing", "dephasing"]
SNR_SHOTS = 10 ** 4

_DATA = {}


def data(task):
    """(input series, targets) of ``task``, loaded once per process."""
    if task not in _DATA:
        _DATA[task] = bm.load_task(task)
    return _DATA[task]


def _r2(X, task, seed, shots, reps=3):
    """{f'{task}|{Ns}': per-target test R^2, f'{task}|{Ns}|val': validation R^2},
    averaged over shot-noise draws."""
    s, Y = data(task)
    out = {}
    for Ns in shots:
        r = 1 if Ns is None else reps
        Xs = [bm.shot_noise(X, Ns, np.random.default_rng(1000 * seed + k)) for k in range(r)]
        fits = [bm.fit(x, Y) for x in Xs]
        out[f"{task}|{Ns}"] = [round(float(v), 7) for v in np.mean([f.test_r2 for f in fits], 0)]
        out[f"{task}|{Ns}|val"] = [round(float(v), 7) for v in np.mean([f.val_r2 for f in fits], 0)]
    return out


def snr(X, Ns=SNR_SHOTS):
    """Median over features of (variation over time) / (shot noise at Ns shots)."""
    F = X[bm.WASH:]
    sig = F.std(0)
    noise = np.sqrt(np.clip(F * (1 - F), 0, None).mean(0) / Ns)
    ok = noise > 1e-15
    return float(np.median(sig[ok] / noise[ok])) if ok.any() else 0.0


def value(result, key):
    """Scalar from a stored unit result.  key = 'task|shots|metric' or
    'task|shots|metric|val' (validation rows), metric in {'cap', 'r2', 'r2raw', 'r2mean',
    'r2meanraw'} ('r2' and 'r2raw' use the first target)."""
    task, Ns, metric, *val = key.split("|")
    r2 = np.asarray(result[f"{task}|{Ns}" + ("|val" if val else "")])
    if metric == "cap":
        return float(np.clip(r2, 0, None).sum())
    if metric == "r2":                       # first target, floored at 0 like the capacities (display)
        return float(max(0.0, r2[0]))
    if metric == "r2raw":                    # first target, unfloored (to rank settings on validation)
        return float(r2[0])
    if metric == "r2mean":                   # mean over all targets (horizons), each floored at 0
        return float(np.clip(r2, 0, None).mean())
    if metric == "r2meanraw":                # the same, unfloored (to rank settings on validation)
        return float(np.mean(r2))
    raise ValueError(metric)


# --------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------- #
def run_unit(cfg):
    """The result of one unit: per-target R^2 of every task and shot budget (and ``snr`` for STM), or the
    channel descriptors of a ``descriptor`` unit."""
    n, seed, kind = cfg["n"], cfg["seed"], cfg["kind"]
    shots = MORE_SHOTS if cfg.get("more_shots") else SHOTS
    if kind == "descriptor":                                  # the back-action channel alone
        from weakqrc import spreading as ps
        r = aq.WeakReadoutReservoir(np.eye(2 ** n), cfg["theta"], cfg["back_action"], settings=("Z",),
                                    phi=cfg.get("phi"))
        R = ps.ptm(r.back_act, n)
        return {"G_P": ps.spreading(R), "transport": ps.transport(R, n),
                "non_unitality": ps.non_unitality(R), "z_memory": float(np.real(R[3 * 4 ** (n - 2), 3 * 4 ** (n - 2)]))}
    if kind == "weak":
        res = aq.WeakReadoutReservoir(aq.reservoir(cfg), cfg["theta"], cfg["back_action"],
                                      phi=cfg.get("phi"), settings=tuple(cfg.get("settings", ("Z", "X", "Y"))),
                                      monitored=cfg.get("monitored"))
        feats = res.features
    elif kind == "noise_gates":                               # gate-based device: noise after every gate
        block = aq.reservoir(cfg)
        feats = lambda s: aq.plain_features_gates(block, s, cfg["noise"], cfg["rate"])
    else:
        raise ValueError(kind)
    out = {}
    for task in cfg.get("tasks", ("stm", "narma", "santafe")):
        X = feats(data(task)[0])
        if task == "stm":
            out["snr"] = snr(X)
        out.update(_r2(X, task, seed, shots))
    return out


# --------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------- #
PHIS = [k * PI / 8 for k in range(1, 8)]                                  # tilts between the two ends
SINGLE_ARMS = ([("dephasing", None), ("amplitude_damping", None)] + [("reset_y", f) for f in PHIS]
               + [("reset_mix", PI / 2), ("random_y", PI / 2), ("reset_x", PI / 2)])
# respiration: the main arms first, then the remaining tilts of the map
RESPIRATION_ARMS = (SINGLE_ARMS[:2] + [("reset_y", PI / 4), ("reset_y", PI / 2), ("reset_y", 3 * PI / 4),
                                       ("reset_x", PI / 2), ("reset_mix", PI / 2), ("random_y", PI / 2)]
                    + [("reset_y", f) for f in (PI / 8, 3 * PI / 8, 5 * PI / 8, 7 * PI / 8)])
MAIN_ARMS = SINGLE_ARMS[:2] + [("reset_y", PI / 2)]                       # plain, damping, tilt pi/2
CIRCUITS = ([dict(family="ising", tau=t) for t in (1.0, 10.0)]
            + [dict(family="trotter", tau=t, steps=int(4 * t)) for t in (1.0, 10.0)]  # dt = 0.25
            + [dict(family="g3", depth=d) for d in (20, 60, 200)])


def experiments():
    """{experiment name: list of unit configurations}."""
    E = {}
    E["readouts"] = [dict(kind="weak", family="ising", n=6, tau=tau, theta=th, back_action=ba, phi=f, seed=s)
                     for ba, f in SINGLE_ARMS for th in THETAS for tau in TAUS for s in SEEDS]
    E["readouts_respiration"] = [dict(kind="weak", family="ising", n=6, tau=tau, theta=th, back_action=ba, phi=f,
                                      seed=s, tasks=["respiration"])
                                 for ba, f in RESPIRATION_ARMS for th in THETAS for tau in TAUS for s in SEEDS]
    # Control: the same R_y(phi) after every read, click or not (a unitary = a different reservoir with the
    # plain readout), every tilt of the map, full grid, the four tasks.
    E["fixed_gate"] = [dict(kind="weak", family="ising", n=6, tau=tau, theta=th, back_action="always_y", phi=f, seed=s,
                            tasks=["stm", "narma", "santafe", "respiration"])
                       for f in PHIS + [PI] for th in THETAS for tau in TAUS for s in SEEDS]
    # the back-action channel alone (conditioned gates only)
    E["descriptors"] = [dict(kind="descriptor", n=6, theta=th, back_action=ba, phi=f, seed=0)
                        for ba, f in SINGLE_ARMS if ba != "random_y" for th in THETAS]
    # Register size: n = 4, 5, 7, 8 qubits (n = 6 is `readouts`), same Ising law (couplings not rescaled
    # with n), plain / damping / tilt pi/2, full theta x tau grid, the four tasks.  Largest registers first.
    E["size"] = [dict(kind="weak", family="ising", n=n, tau=tau, theta=th, back_action=ba, phi=f, seed=s,
                      tasks=["stm", "narma", "santafe", "respiration"])
                 for n in (8, 7, 5, 4) for ba, f in MAIN_ARMS for th in THETAS for tau in TAUS for s in SEEDS]
    # Gate-based reservoirs: the analog Ising evolution, its Trotter circuit and random G3 circuits
    E["circuits"] = [dict(kind="weak", n=6, theta=th, back_action=ba, phi=f, seed=s, more_shots=True, **fam)
                     for fam in CIRCUITS for ba, f in MAIN_ARMS for th in THETAS for s in SEEDS]
    # The analog Ising reservoir and its Trotter circuit (dt = 0.25) at tau = 3, the evolution time of Fig. 2 and
    # Table 1; same readouts, theta grid and shot budgets as `circuits`.
    E["circuits_tau3"] = [dict(kind="weak", n=6, theta=th, back_action=ba, phi=f, seed=s, more_shots=True, **fam)
                          for fam in (dict(family="ising", tau=3.0), dict(family="trotter", tau=3.0, steps=12))
                          for ba, f in MAIN_ARMS for th in THETAS for s in SEEDS]
    # The fixed-gate control on random circuits (the Trotterised Ising circuit equals the analog one): the
    # fixed gate at every tilt and the random gate, same theta grid and shot budgets as `circuits`.
    E["circuits_fixed_gate"] = [dict(kind="weak", n=6, theta=th, back_action=ba, phi=f, seed=s, more_shots=True,
                                     tasks=["stm", "narma", "santafe"], family="g3", depth=d)
                                for d in (60, 200)
                                for ba, f in [("always_y", x) for x in PHIS + [PI]] + [("random_y", PI / 2)]
                                for th in THETAS for s in SEEDS]
    # deeper random circuits (1000, 2000 gates per input): plain, damping, tilt, and the same gate after every read
    E["circuits_deep"] = [dict(kind="weak", n=6, theta=th, back_action=ba, phi=f, seed=s, more_shots=True,
                               tasks=["stm", "narma", "santafe"], family="g3", depth=d)
                          for d in (1000, 2000)
                          for ba, f in MAIN_ARMS + [("always_y", x) for x in PHIS + [PI]]
                          for th in THETAS for s in SEEDS]
    # Tilt axis on gate-based reservoirs: random circuits (no conserved axis) vs the Trotterised Ising
    # circuit (ZZ couplings conserve populations), phi = pi/2.
    E["circuits_axis"] = [dict(kind="weak", n=6, theta=th, back_action=ba, phi=PI / 2, seed=s, **fam)
                          for fam in ([dict(family="g3", depth=d) for d in (20, 60, 200)]
                                      + [dict(family="trotter", tau=10.0, steps=40)])
                          for ba in ("reset_y", "reset_x") for th in THETAS for s in SEEDS]
    # each measurement basis on its own (21 features), for the two tilt axes
    E["per_basis"] = [dict(kind="weak", family="ising", n=6, tau=3.0, theta=5 * PI / 8, back_action=ba,
                           phi=PI / 2, seed=s, settings=[b], tasks=["stm", "santafe"])
                      for ba in ("reset_y", "reset_x") for b in ("Z", "X", "Y") for s in SEEDS]
    # device noise after every gate (plain reservoir, no back-action)
    E["gate_noise"] = [dict(kind="noise_gates", n=6, noise=k, rate=g, seed=s, **fam)
                       for fam in (dict(family="trotter", tau=1.0, steps=4), dict(family="g3", depth=60))
                       for k in NOISES for g in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1) for s in SEEDS]
    # amplitude damping after every gate on random circuits (the model of Domingo et al. 2023), more depths
    E["gate_noise_depth"] = [dict(kind="noise_gates", n=6, noise="amplitude_damping", rate=g, seed=s, family="g3",
                                  depth=d, tasks=["stm", "narma", "santafe"])
                             for d in (20, 200, 1000) for g in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1) for s in SEEDS]
    # Hardware-like reservoir: nearest-neighbour chain (no SWAPs on heavy-hex), all qubits read or only
    # the input qubit and memory qubits 1, 3, 5 (one ancilla each); tau <= 30 (Trotter depth).
    E["chain"] = [dict(kind="weak", family="ising_chain", n=6, tau=tau, theta=th, back_action=ba, phi=f, seed=s,
                       tasks=["stm", "narma", "santafe", "respiration"], **({} if mon is None else {"monitored": mon}))
                  for mon in (None, [0, 1, 3, 5]) for ba, f in MAIN_ARMS
                  for th in THETAS for tau in (1.0, 3.0, 10.0, 30.0) for s in SEEDS]
    return E


# --------------------------------------------------------------------- #
# Classical baseline and persistence, with per-target R^2
# --------------------------------------------------------------------- #
ESN_TASKS = bm.TASKS


def esn_table(force=False):
    """{f'{task}|N{N}': {'r2': per-target mean test R^2, 'hp': hyperparameters}} for ESN_TASKS."""
    p = os.path.join(OUT, "esn.json")
    if os.path.exists(p) and not force:
        return read_json(p)
    from weakqrc import esn as crc
    out = {f"{t}|N{N}": crc.esn_r2(t, N) for N in (6, 63) for t in ESN_TASKS}
    os.makedirs(OUT, exist_ok=True)
    write_json(p, out, indent=1)
    return out


def persistence_r2(task):
    """Test R^2 per horizon of the naive forecast x_{t+h} = x_t (Santa Fe, respiration)."""
    s, Y = data(task)
    _, _, te = bm.rows(len(s))
    return [float(1 - np.mean((s[te] - Y[te, h]) ** 2) / np.var(Y[te, h])) for h in range(Y.shape[1])]


# --------------------------------------------------------------------- #
# Purity of the memory qubits, and how much each reservoir unitary mixes
# --------------------------------------------------------------------- #
TRACE_ARMS = [("plain", "dephasing", None), ("same gate every read", "always_y", 7 * PI / 8),
              ("conditioned flip, no coherence", "reset_mix", PI / 2), ("damping", "amplitude_damping", None),
              ("tilted reset", "reset_y", PI / 2)]


def _trace_unit(args):
    ba, phi, tau, seed, steps = args
    n = 6
    u = bm.load_task("stm")[0][:steps]
    r = aq.WeakReadoutReservoir(aq.ising(n, tau, seed), PI / 2, ba, phi=phi)
    return r.purity(u).mean(0).tolist()             # memory qubits 1..n-1, averaged over the settings


def purity_trace(force=False, workers=4, tau=3.0, steps=300):
    """{arm: mean purity of the memory qubits after the read of step t, t = 0..steps-1}: theta = pi/2, the
    three measurement settings and 3 instances averaged; 'sem': {arm: its standard error over the instances}."""
    p = os.path.join(OUT, "purity_trace.json")
    if os.path.exists(p) and not force:
        return read_json(p)
    jobs = [(ba, phi, tau, s, steps) for _, ba, phi in TRACE_ARMS for s in (1, 2, 3)]
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(_trace_unit, jobs)
    out = {"tau": tau}
    for (ba, phi, *_), r in zip(jobs, res):
        lab = [l for l, b, f in TRACE_ARMS if b == ba and f == phi][0]
        out.setdefault(lab, []).append(r)
    out = {k: (v if k == "tau" else np.mean(v, 0).tolist()) for k, v in out.items()} | {
        "sem": {k: (np.std(v, 0, ddof=1) / np.sqrt(len(v))).tolist() for k, v in out.items() if k != "tau"}}
    write_json(p, out)
    return out


SETTING_ARMS = [("damping", "amplitude_damping", None), ("tilted reset", "reset_y", PI / 2),
                ("tilted reset about x", "reset_x", PI / 2)]


def _setting_unit(args):
    ba, phi, h, seed, tau, steps = args
    n = 6
    u = bm.load_task("stm")[0][:steps]
    r = aq.WeakReadoutReservoir(aq.ising(n, tau, seed, h_over_Js=h), PI / 2, ba, phi=phi)
    P = r.purity(u)                                  # memory qubits 1..n-1
    return {b: float(P[i, 50:].mean()) for i, b in enumerate(r.settings)}


def purity_by_setting(force=False, workers=4, tau=3.0, steps=150):
    """{'<arm>|h<h/Js>': {setting: purity}}: mean purity of the memory qubits over reads 50..steps-1 in each
    measurement setting, theta = pi/2, 3 instances; with the transverse field (h/Js = 0.1, as everywhere) and
    without it (0).  The Ising couplings conserve lab-frame Z, so what survives depends on the setting."""
    p = os.path.join(OUT, "purity_by_setting.json")
    if os.path.exists(p) and not force:
        return read_json(p)
    jobs = [(ba, phi, h, s, tau, steps) for _, ba, phi in SETTING_ARMS for h in (0.1, 0.0) for s in (1, 2, 3)]
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(_setting_unit, jobs)
    out = {"tau": tau}
    for (ba, phi, h, *_), r in zip(jobs, res):
        lab = [l for l, b, f in SETTING_ARMS if b == ba and f == phi][0]
        out.setdefault(f"{lab}|h{h:g}", []).append(r)
    out = {k: (v if k == "tau" else {b: float(np.mean([r[b] for r in v])) for b in v[0]}) for k, v in out.items()}
    write_json(p, out, indent=1)
    return out


MIXING_FAMS = ([(f"Ising, tau = {t:g}", dict(family="ising", tau=t)) for t in TAUS]
               + [(f"random circuit, {d} gates", dict(family="g3", depth=d)) for d in (20, 60, 200, 1000, 2000)])


def _mixing_unit(args):
    from weakqrc import spreading as ps
    lab, fam, seed = args
    block = aq.reservoir(dict(fam, n=6, seed=seed))
    U = aq.unitary(block, 6)
    G = ps.spreading(ps.ptm(lambda m: U @ m @ U.conj().T, 6))
    d = aq.WeakReadoutReservoir(block, PI / 2, "dephasing").echo(bm.load_task("stm")[0][:400], seed=0)
    below = np.flatnonzero(np.maximum.accumulate(d[::-1])[::-1] < 1e-3)
    return G, float(below[0]) if below.size else float(len(d))


def reservoir_mixing(force=False, workers=4):
    """For each reservoir: Pauli spreading of its unitary U (one input step), and the steps the plain readout
    (theta = pi/2) needs to forget its initial state (two runs from different random states agree to 1e-3);
    3 instances."""
    p = os.path.join(OUT, "reservoir_mixing.json")
    if os.path.exists(p) and not force:
        return read_json(p)
    jobs = [(lab, fam, s) for lab, fam in MIXING_FAMS for s in (1, 2, 3)]
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(_mixing_unit, jobs)
    out = {}
    for (lab, *_), r in zip(jobs, res):
        out.setdefault(lab, []).append(r)
    out = {k: {"G_P": float(np.mean([x[0] for x in v])), "forget": float(np.mean([x[1] for x in v]))}
           for k, v in out.items()}
    write_json(p, out, indent=1)
    return out


# --------------------------------------------------------------------- #
# Finite shots simulated shot by shot (trajectories), at the operating points of Fig. 2
# --------------------------------------------------------------------- #
SAMPLED_ARMS = {"phase damping": ("readouts", "dephasing", [None]),
                "amplitude damping": ("readouts", "amplitude_damping", [None]),
                "tilted reset": ("readouts", "reset_y", PHIS),
                "random flip": ("readouts", "reset_mix", [PI / 2]),
                "unconditioned tilt": ("fixed_gate", "always_y", PHIS + [PI])}
SAMPLED_POINTS = [("stm", 1.0), ("stm", 3.0), ("stm", 10.0), ("santafe", 3.0)]
_TEST_METRIC = {"stm": "cap", "santafe": "r2mean", "respiration": "r2"}
_VAL_METRIC = {"stm": "cap", "santafe": "r2meanraw", "respiration": "r2raw"}


def _choose(name, task, Ns, w, phis):
    """(theta, phi) with the best mean validation score over the instances (as the notebook's pick_phi)."""
    best = None
    for f in phis:
        ww = dict(w) if f is None else dict(w, phi=f)
        for (th,), v in table(name, f"{task}|{Ns}|{_VAL_METRIC[task]}|val", ("theta",), ww).items():
            if best is None or v[0] > best[0]:
                best = (v[0], th, f)
    return best[1], best[2]


def _operating_point(name, task, tau, ba, theta, phi):
    """[(configuration, result)] of the cached units of experiment ``name`` at one operating point, one per instance."""
    return [(c, r) for c, r in zip(load(name)["configs"], load(name)["results"])
            if (c.get("back_action") == ba and c.get("tau") == tau and c.get("theta") == theta and c.get("phi") == phi
                and task in c.get("tasks", ("stm", "narma", "santafe")))]


def _sampled_unit(args):
    task, tau, lab, ba, theta, phi, seed, analytic, rs = args
    from weakqrc import trajectories as tj
    s, Y = data(task)
    X = tj.features(aq.ising(6, tau, seed), s, theta, ba, phi=phi, shots=SNR_SHOTS, rng=np.random.default_rng(rs))
    return dict(task=task, tau=tau, readout=lab, seed=seed, theta=theta, phi=phi,
                sampled=_score(task, bm.readout_r2(X, Y)), sampled_val=_score(task, bm.val_r2(X, Y)),
                analytic=analytic)


def sampled_check(force=False, workers=16, path=None):
    """Every readout at the (theta, phi) chosen on validation at 1e4 shots (as in Fig. 2), each instance simulated
    shot by shot with 1e4 shots (weakqrc.trajectories), so the features share their measurement records; next to
    the score with the analytic shot noise of the same configuration (mean of 3 draws).  ``path``: where to
    keep it (default results/sampled_check.json)."""
    p = path or os.path.join(OUT, "sampled_check.json")
    if os.path.exists(p) and not force:
        return read_json(p)
    jobs = []
    for task, tau in SAMPLED_POINTS:
        for k, (lab, (name, ba, phis)) in enumerate(SAMPLED_ARMS.items()):
            theta, phi = _choose(name, task, SNR_SHOTS, dict(back_action=ba, tau=tau), phis)
            for c, r in _operating_point(name, task, tau, ba, theta, phi):
                cached = value(r, f"{task}|{SNR_SHOTS}|{_TEST_METRIC[task]}")
                jobs.append((task, tau, lab, ba, theta, phi, c["seed"], cached, [c["seed"], int(tau), k, len(task)]))
    print(f"[sampled check] {len(jobs)} trajectory runs", flush=True)
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool:
        out = pool.map(_sampled_unit, jobs)
    write_json(p, out, indent=1)
    return out


GAP_POINTS = [(t, tau) for t in ("stm", "santafe", "respiration") for tau in (1.0, 3.0, 10.0)]


def _score(task, r2):
    r2 = np.asarray(r2)
    return {"cap": float(np.clip(r2, 0, None).sum()), "r2mean": float(np.clip(r2, 0, None).mean()),
            "r2": float(max(0.0, r2[0]))}[_TEST_METRIC[task]]


def _gap_unit(args):
    task, tau, lab, ba, theta, phi, seed, cached = args
    s, Y = data(task)
    X = aq.WeakReadoutReservoir(aq.ising(6, tau, seed), theta, ba, phi=phi).features(s)
    xs = [bm.shot_noise(X, SNR_SHOTS, np.random.default_rng(1000 * seed + k)) for k in range(3)]
    out = {g: _score(task, np.mean([bm.readout_r2(x, Y, gap=g) for x in xs], 0)) for g in (0, bm.HMAX)}
    return dict(task=task, tau=tau, readout=lab, seed=seed, theta=theta, phi=phi, cached=cached,
                gap0=out[0], gap6=out[bm.HMAX])


def gap_check(force=False, workers=16):
    """The operating points of Fig. 2 (1e4 shots, the five readouts, 10 instances) re-scored with the training and
    validation rows purged of targets that reach into the next validation or test block (tasks.rows, gap = 6).
    gap0 reproduces the cached score (a consistency check); gap6 is the purged one."""
    p = os.path.join(OUT, "gap_check.json")
    if os.path.exists(p) and not force:
        return read_json(p)
    jobs = []
    for task, tau in GAP_POINTS:
        for lab, (name, ba, phis) in SAMPLED_ARMS.items():
            name = "readouts_respiration" if (task == "respiration" and name == "readouts") else name
            theta, phi = _choose(name, task, SNR_SHOTS, dict(back_action=ba, tau=tau), phis)
            for c, r in _operating_point(name, task, tau, ba, theta, phi):
                cached = value(r, f"{task}|{SNR_SHOTS}|{_TEST_METRIC[task]}")
                jobs.append((task, tau, lab, ba, theta, phi, c["seed"], cached))
    print(f"[gap check] {len(jobs)} units", flush=True)
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool:
        out = pool.map(_gap_unit, jobs)
    write_json(p, out, indent=1)
    return out


# --------------------------------------------------------------------- #
# Runner + cache: results/<name>-<hash of the configurations>.json
# --------------------------------------------------------------------- #
def _key(cfg):
    """A canonical string of a configuration, for the hash of an experiment."""
    return json.dumps(cfg, sort_keys=True, default=str)


def _path(name, configs):
    h = hashlib.sha1(json.dumps([_key(c) for c in configs]).encode()).hexdigest()[:10]
    return os.path.join(OUT, f"{name}-{h}.json")


def _indexed(item):
    i, cfg = item
    return i, run_unit(cfg)


def run(name, workers=8):
    """Run every unit of experiment ``name`` not cached yet on ``workers`` processes and write the experiment's file."""
    configs = experiments()[name]
    p = _path(name, configs)
    if os.path.exists(p):
        print(f"[{name}] cached: {os.path.basename(p)}", flush=True)
        return
    parts = os.path.join(OUT, "parts", os.path.basename(p)[:-5])
    os.makedirs(parts, exist_ok=True)
    todo = [i for i in range(len(configs)) if not os.path.exists(os.path.join(parts, f"{i}.json"))]
    t0 = time.time()
    print(f"[{name}] {len(todo)} of {len(configs)} units to run", flush=True)
    if todo:
        from multiprocessing import get_context
        with get_context("spawn").Pool(max(1, min(workers, len(todo)))) as pool:
            for k, (i, r) in enumerate(pool.imap_unordered(_indexed, [(i, configs[i]) for i in todo])):
                with open(os.path.join(parts, f"{i}.json"), "w") as f:
                    json.dump(r, f)
                if (k + 1) % 50 == 0:
                    print(f"[{name}] {k + 1}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)
    results = []
    for i in range(len(configs)):
        with open(os.path.join(parts, f"{i}.json")) as f:
            results.append(json.load(f))
    with open(p, "w") as f:
        json.dump({"name": name, "configs": configs, "results": results}, f)
    print(f"[{name}] {len(configs)} units in {time.time() - t0:.0f} s -> {os.path.basename(p)}", flush=True)


_LOADED = {}


def load(name):
    """The cached experiment ``name``: {'name', 'configs', 'results'}."""
    if name in _LOADED:
        return _LOADED[name]
    configs = experiments()[name]
    p = _path(name, configs)
    if not os.path.exists(p):
        raise RuntimeError(f"'{name}' not computed: python -m weakqrc.campaign --run {name}")
    with open(p) as f:
        _LOADED[name] = json.load(f)
    return _LOADED[name]


def table(name, key, group, where=None):
    """{group values: (mean, sample std, n)} of value(result, key) over instances, filtered by ``where``.
    key = 'task|shots|metric' (see ``value``) or 'snr'."""
    d = load(name)
    acc = {}
    for c, r in zip(d["configs"], d["results"]):
        if where and any(c.get(k) != v for k, v in where.items()):
            continue
        v = r["snr"] if key == "snr" else value(r, key)
        acc.setdefault(tuple(c.get(k) for k in group), []).append(v)
    return {g: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) for g, v in acc.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the experiments of the paper notebook and cache them in results/.")
    ap.add_argument("--run", default=None, help="comma-separated experiment names")
    ap.add_argument("--list", action="store_true", help="list the experiments and whether they are cached")
    ap.add_argument("--workers", type=int, default=8, help="parallel processes")
    ap.add_argument("--esn", action="store_true", help="the classical ESN baseline (results/esn.json)")
    ap.add_argument("--trace", action="store_true", help="recompute the purity of the memory qubits")
    ap.add_argument("--mixing", action="store_true", help="recompute the mixing of each reservoir unitary")
    ap.add_argument("--sampled", action="store_true", help="recompute the shot-by-shot check (Appendix D)")
    ap.add_argument("--gap", action="store_true", help="recompute the scores with purged rows")
    a = ap.parse_args()
    E = experiments()
    if a.list or not (a.run or a.esn or a.trace or a.mixing or a.sampled or a.gap):
        for k, v in E.items():
            print(f"{k:22s} {len(v):5d} units   {'cached' if os.path.exists(_path(k, v)) else 'not run'}")
    if a.run:
        for name in a.run.split(","):
            run(name, a.workers)
    if a.esn:
        esn_table()
        print("[esn] cached", flush=True)
    if a.trace:
        purity_trace(force=True, workers=a.workers)
        purity_by_setting(force=True, workers=a.workers)
        print("[purity trace] cached", flush=True)
    if a.mixing:
        reservoir_mixing(force=True, workers=a.workers)
        print("[reservoir mixing] cached", flush=True)
    if a.sampled:
        sampled_check(force=True, workers=a.workers)
        print("[sampled check] cached", flush=True)
    if a.gap:
        gap_check(force=True, workers=a.workers)
        print("[gap check] cached", flush=True)
