"""Submit and record the hardware experiment (or its local rehearsal), with eigenkit.

The experiment: STM on the 6-qubit chain instance chosen in select_instance.py, tau = 3 (3 Trotter steps),
plain / damping / tilted readouts with the coherent conditional gate (hardware/circuits.py), the three measurement
settings, and 368-step windows overlapping by 50 steps (hardware/noisy.py) -> 3 x 3 x 3 = 27 circuits, plus 2
readout-calibration circuits.  ``eigenkit.reservoir.submit_clicks`` builds and submits the circuits of each readout
(one ``DeviceRun``), with SamplerV2 on the backend, so the same code path serves

    --backend aer-ideal        noiseless Aer, real sampled shots
    --backend heron-noise      Aer with the target and NoiseModel.from_backend(FakeKingston), the Heron r2 noise
                               model of hardware/noisy.py: gate errors, T1/T2 relaxation during gates and idle
                               (delay) periods, readout errors
    --backend ibm:<name>       an IBM device (needs a saved QiskitRuntimeService account; run by the user)

``--schedule`` sets how the circuits are compiled for a device: 'none' (no explicit idle periods) or 'alap' (ALAP
schedule with delays, so idle qubits decay as on the device; the setting for the device run).

Every step ends with a barrier before its measurements (eigenkit's series circuit).  Without it the transpiler
merges single-qubit rotations across the step boundary, and qubits then idle in a rotated basis, where dephasing
scrambles their populations: on the Heron noise model (memory qubit 3 has T2 = 23 us) the click rates moved by up to
30 standard errors from the exact prediction; with the barrier they agree with it.

For every circuit the click bits of each step are reduced to features (single and pair click rates of the 4 read
bits), saved with the bits to results/hardware_runs/<backend>[_<schedule>]_seed<instance>/.

    python -m hardware.run_hardware --backend heron-noise --schedule alap
    python -m hardware.run_hardware --backend ibm:ibm_marrakesh --schedule alap --layout q0,...,q8 --dry-run
    python -m hardware.run_hardware --backend ibm:ibm_marrakesh --schedule alap --layout q0,...,q8
    python -m hardware.run_hardware --backend ibm:ibm_marrakesh --schedule alap --retrieve

eigenkit submits one job per window and setting; ``provider`` sets the sampler options (dynamical decoupling and
twirling off).  --dry-run reports the jobs without compiling them.

Each readout is one run: its jobs are submitted one after another (a window and setting per job, the readout
calibration with the first readout), and the run is saved to run_<readout>.json at once, so --retrieve can collect
the results later.  The run of 2026-10-20 was submitted by an earlier version of this script, which
grouped the circuits of a window into one job, every readout and setting interleaved, in one Batch; its files have
the same format, plus <run>/jobs.json (read by fetch_bits.py and check_drift.py).
"""

import argparse
import collections
import itertools
import os
from dataclasses import replace

import numpy as np

from hardware.circuits import READOUTS, TAU
from weakqrc import RESULTS, read_json, write_json

SETTINGS = ("Z", "X", "Y")
IDLE_US = 5.6   # idle time of a memory qubit per input step (barrier before the measurements, ALAP schedule)
READ_US = 0.3   # time an ancilla spends in superposition during the read and the conditional gate


def best_layout(backend, idle_us=IDLE_US, read_us=READ_US):
    """Chain s0..s5 plus private ancillas on s1, s3, s5 (s0 is read directly) with the fewest expected errors per
    input step: CZ errors (6 per chain bond, 2-3 per ancilla bond), readout errors of the 4 read qubits, and
    dephasing of the 5 memory qubits while they idle, idle_us / 2 T2 each (a short-T2 memory qubit scrambles
    its populations between reads, see the module doc), and of the 3 ancillas during the read, read_us / 2 T2."""
    t = backend.target
    deph = lambda q, us: us * 1e-6 / (2 * (backend.qubit_properties(q).t2 or 1e-9))
    adj = collections.defaultdict(set)
    for u, v in backend.coupling_map.get_edges():
        adj[u].add(v)
        adj[v].add(u)
    cz = lambda u, v: t["cz"][(u, v)].error if (u, v) in t["cz"] else t["cz"][(v, u)].error
    ro = lambda q: t["measure"][(q,)].error
    best = None

    def dfs(path):
        nonlocal best
        if len(path) == 6:
            free = {i: [w for w in adj[path[i]] if w not in path and sum(w in adj[p] for p in path) == 1]
                    for i in (1, 3, 5)}
            for ch in itertools.product(*free.values()):
                if len(set(ch)) < 3:
                    continue
                score = (6 * sum(cz(path[i], path[i + 1]) for i in range(5))
                         + 3 * sum(cz(path[i], a) for i, a in zip((1, 3, 5), ch))
                         + sum(ro(q) for q in list(ch) + [path[0]])
                         + sum(deph(q, idle_us) for q in path[1:]) + sum(deph(a, read_us) for a in ch))
                if best is None or score < best[0]:
                    best = (score, list(path) + list(ch))
            return
        for w in adj[path[-1]]:
            if w not in path:
                dfs(path + [w])

    for q in adj:
        dfs([q])
    return best[1]


def get_backend(name):
    """The backend the circuits are compiled for and run on: noiseless Aer, Aer with the noise model of FakeKingston
    (its target and NoiseModel.from_backend, as in hardware/noisy.py), or an IBM device."""
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    if name == "aer-ideal":
        return AerSimulator(method="statevector")
    if name == "heron-noise":
        return AerSimulator.from_backend(FakeKingston())
    if name.startswith("ibm:"):
        from qiskit_ibm_runtime import QiskitRuntimeService
        return QiskitRuntimeService().backend(name[4:])
    raise ValueError(name)


def provider(name, shots, layout, schedule):
    """The eigenkit provider of a run: SamplerV2 on the backend, compiled at optimisation level 2 (seed 1) on
    ``layout``; ``schedule='alap'`` makes the idle periods explicit as delays.  On a device, dynamical decoupling and
    twirling are off (the idle periods are explicit, and decoupling would hurt here)."""
    from eigenkit.configs import QiskitRuntimeConfig
    opts = ({"dynamical_decoupling": {"enable": False}, "twirling": {"enable_gates": False, "enable_measure": False}}
            if name.startswith("ibm:") else {})
    ideal = name == "aer-ideal"                          # noiseless: the logical circuit (same physics)
    return QiskitRuntimeConfig(backend_instance=get_backend(name), shots=shots, primitive="sampler",
                               optimization_level=1 if ideal else 2, seed_transpiler=1,
                               initial_layout=None if ideal else tuple(layout),
                               scheduling_method=None if ideal or schedule == "none" else "alap",
                               primitive_options=opts)


def experiment(task="stm"):
    """[(readout name, phi, theta, WeakReadout)] of the experiment and its input series."""
    from hardware import circuits as hc
    from hardware import run_noisy as rn
    from weakqrc import tasks as bm
    s, _ = bm.load_task(task)
    out = []
    for ba, phi in READOUTS:
        theta = rn.chosen_theta(task, ba, phi, TAU)
        out.append((ba, phi, theta, hc.readout(theta, ba, phi, SETTINGS)))
    return out, s


def circuit_keys(n_steps):
    """The keys of the saved circuits, in the order of the files circuitNN.npz: every readout, setting and window
    (as hardware/analyse.py and hardware/bootstrap.py read them)."""
    from hardware import noisy as hn
    keys = []
    for ba, _ in READOUTS:
        for b in SETTINGS:
            for w, s0 in enumerate(hn.window_starts(n_steps)):
                keys.append(dict(readout=ba, setting=b, window=w, start=s0))
    return keys


def submit(name, seed, shots, outdir, layout, schedule, dry_run=False):
    """Submit one ``DeviceRun`` per readout (every setting and window; the readout calibration with the first), and
    save each at once to <outdir>/run_<readout>.json, so ``--retrieve`` can collect the results later.  A readout
    whose run is saved already is not submitted again.  Returns {readout: (DeviceRun, theta)} of the runs submitted
    now."""
    from eigenkit.reservoir import submit_clicks

    from hardware import circuits as hc
    from hardware import noisy as hn
    readouts, s = experiment()
    starts = hn.window_starts(len(s))
    print(f"{len(readouts)} readouts x {len(SETTINGS)} settings x {len(starts)} windows (starts {starts}) "
          f"= {len(readouts) * len(SETTINGS) * len(starts)} jobs + 2 calibration jobs, {shots} shots each", flush=True)
    if dry_run:
        return {}
    circuit = hc.step_circuit(seed, provider(name, shots, layout, schedule))
    runs = {}
    for k, (ba, phi, theta, r) in enumerate(readouts):
        p = os.path.join(outdir, f"run_{ba}.json")
        if os.path.exists(p):
            print(f"  {ba}: already submitted", flush=True)
            continue
        run = submit_clicks(circuit, s, r, window=hn.WINDOW, overlap=hn.WASH, calibrate=k == 0,
                            tags={"experiment": "weak-readout-stm", "readout": ba})
        write_json(p, dict(readout=ba, phi=phi, theta=theta, run=run.to_json()))
        runs[ba] = (run, theta)
        print(f"  {ba}: submitted {len(run.entries)} jobs", flush=True)
    return runs


def retrieve(name, seed, shots, outdir, layout, schedule, runs=None):
    """Wait for the runs and save every circuit's features (circuitNN.npz), its click bits (bits/circuitNN.npz, for
    hardware/bootstrap.py) and the readout errors of the day (manifest.json).  ``runs`` ({readout: (DeviceRun,
    theta)}, from ``submit``) are collected as they are; the others are attached again from <outdir>/run_*.json,
    which needs an IBM device (a local simulator keeps its results only in the process that ran it)."""
    from eigenkit.reservoir import DeviceRun

    from hardware import circuits as hc
    from hardware.fetch_bits import pack
    runs = runs or {}
    circuit = hc.step_circuit(seed, provider(name, shots, layout, schedule))
    man_path = os.path.join(outdir, "manifest.json")
    man = read_json(man_path)
    keys = man["circuits"]
    os.makedirs(os.path.join(outdir, "bits"), exist_ok=True)
    for ba, _ in READOUTS:
        p = os.path.join(outdir, f"run_{ba}.json")
        if ba in runs:
            run, theta = runs[ba]
        elif not os.path.exists(p):
            print(f"  {ba}: not submitted", flush=True)
            continue
        elif not name.startswith("ibm:"):
            print(f"  {ba}: a local run cannot be attached again; delete {p} and run it again", flush=True)
            continue
        else:
            saved = read_json(p)
            run, theta = DeviceRun.from_json(saved["run"], circuit), saved["theta"]
        res = run.result()
        if res.readout_errors is not None:
            man["readout_errors"] = np.asarray(res.readout_errors).tolist()
            man["measured_qubits"] = list(res.measured_qubits) if res.measured_qubits is not None else None
        for (s0, b), clicks in res.clicks.items():
            i = next(i for i, k in enumerate(keys) if k["readout"] == ba and k["setting"] == b and k["start"] == s0)
            one = replace(res.readout, measurement_bases=(b,))
            meta = {k: str(v) for k, v in dict(keys[i], theta=theta).items()}
            X = one.click_frequencies(clicks[None], res.n_qubits)
            np.savez(os.path.join(outdir, f"circuit{i:02d}.npz"), X=X, **meta)
            np.savez_compressed(os.path.join(outdir, "bits", f"circuit{i:02d}.npz"), bits=pack(clicks))
        print(f"  {ba}: saved {len(res.clicks)} circuits", flush=True)
    write_json(man_path, man, indent=1)
    missing = [i for i in range(len(keys)) if not os.path.exists(os.path.join(outdir, f"circuit{i:02d}.npz"))]
    print(f"  {len(keys) - len(missing)} of {len(keys)} circuits saved" + (f"; missing: {missing}" if missing else ""),
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="aer-ideal")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--shots", type=int, default=10 ** 4)
    ap.add_argument("--schedule", choices=("none", "alap"), default="none")
    ap.add_argument("--layout", default=None,
                    help="comma-separated physical qubits s0..s5, a1, a3, a5 (default: best_layout)")
    ap.add_argument("--dry-run", action="store_true", help="report the jobs, submit nothing")
    ap.add_argument("--retrieve", action="store_true", help="collect the results of the runs already submitted")
    a = ap.parse_args()
    tag = "" if a.schedule == "none" else f"_{a.schedule}"
    outdir = os.path.join(RESULTS, "hardware_runs", a.backend.replace(":", "_") + f"{tag}_seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)
    if a.layout:
        layout = [int(x) for x in a.layout.split(",")]
    elif a.backend == "aer-ideal":
        layout = None
    else:
        from qiskit_ibm_runtime.fake_provider import FakeKingston
        layout = best_layout(get_backend(a.backend) if a.backend.startswith("ibm:") else FakeKingston())
    man_path = os.path.join(outdir, "manifest.json")
    if a.retrieve:
        layout = read_json(man_path)["layout"]
        retrieve(a.backend, a.seed, a.shots, outdir, layout, a.schedule)
        raise SystemExit
    from weakqrc import tasks as bm
    keys = circuit_keys(len(bm.load_task("stm")[0]))
    if not a.dry_run:
        # Keep what an earlier submission recorded (the readout errors), when the manifest is written again.
        man = read_json(man_path) if os.path.exists(man_path) else {}
        man.update({"layout": layout, "circuits": keys, "shots": a.shots, "schedule": a.schedule, "backend": a.backend})
        write_json(man_path, man, indent=1)
    print(f"{len(keys)} circuits, layout {layout}, {a.shots} shots, schedule {a.schedule} -> {outdir}", flush=True)
    runs = submit(a.backend, a.seed, a.shots, outdir, layout, a.schedule, dry_run=a.dry_run)
    if not a.dry_run:
        # On a device, interrupt freely: --retrieve picks the runs up again.
        retrieve(a.backend, a.seed, a.shots, outdir, layout, a.schedule, runs)
