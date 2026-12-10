"""Did the device drift during a hardware run?  For each job of the run: when it ran, and the calibration the
device had then (IBM keeps the history), for the qubits and CZ pairs of the layout, next to the calibration file
the prediction was made from.  Changes of more than 30% against the file are flagged with *.

    python -m hardware.check_drift results/hardware_runs/<run folder> data/calibrations/<file>.csv

Needs the saved IBM Quantum account (the user's); reads only, submits nothing.
"""
import argparse
import glob
import os

from weakqrc import read_json

NAMES = ["s0", "s1", "s2", "s3", "s4", "s5", "a1", "a3", "a5"]


def pairs(layout):
    """CZ pairs used: the chain s0-s1-...-s5 and each memory qubit with its ancilla."""
    return [(layout[i], layout[i + 1]) for i in range(5)] + [(layout[i], a) for i, a in zip((1, 3, 5), layout[6:])]


def snapshot_props(props, layout):
    """{quantity: value} from a BackendProperties at one time (None when a value is missing)."""
    def get(f):
        try:
            v = f()
            return float(v) if v is not None else None
        except Exception:
            return None

    def cz(u, v):
        for a, b in ((u, v), (v, u)):
            e = get(lambda: props.gate_error("cz", [a, b]))
            if e is not None:
                return e
        return None

    out = {}
    for n, q in zip(NAMES, layout):
        out[f"{n} T1 (us)"] = get(lambda: props.t1(q) * 1e6)
        out[f"{n} T2 (us)"] = get(lambda: props.t2(q) * 1e6)
        if n == "s0" or n.startswith("a"):                        # the read qubits
            out[f"{n} P(1|0)"] = get(lambda: props.qubit_property(q, "prob_meas1_prep0")[0])
            out[f"{n} P(0|1)"] = get(lambda: props.qubit_property(q, "prob_meas0_prep1")[0])
    for u, v in pairs(layout):
        out[f"CZ {NAMES[layout.index(u)]}-{NAMES[layout.index(v)]}"] = cz(u, v)
    return out


def snapshot_csv(path, layout):
    """The calibration of the qubits and CZ pairs of ``layout`` in the calibration file ``path``."""
    from hardware import device
    b = device.from_calibration_csv(path)
    t = b.target
    out = {}
    for n, q in zip(NAMES, layout):
        out[f"{n} T1 (us)"] = b.qubit_properties(q).t1 * 1e6
        out[f"{n} T2 (us)"] = b.qubit_properties(q).t2 * 1e6
        if n == "s0" or n.startswith("a"):
            out[f"{n} P(1|0)"], out[f"{n} P(0|1)"] = b.readout_probs[q]
    for u, v in pairs(layout):
        e = t["cz"][(u, v)].error if (u, v) in t["cz"] else t["cz"][(v, u)].error
        out[f"CZ {NAMES[layout.index(u)]}-{NAMES[layout.index(v)]}"] = e
    return out


def _jobs(run):
    """[(job id, what it ran)] of a run: from <run>/jobs.json (the run of 2026-10-20), or from the
    <run>/run_<readout>.json that hardware/run_hardware.py saves."""
    listed = os.path.join(run, "jobs.json")
    if os.path.exists(listed):
        return [(rec["job_id"], rec["circuits"]) for rec in read_json(listed)]
    out = []
    for p in sorted(glob.glob(os.path.join(run, "run_*.json"))):
        for e in read_json(p)["run"]["entries"]:
            out.append((e["job_id"], (e.get("basis"), e.get("start"))))
    return out


def job_times(service, run):
    """[(job id, what it ran, start time of execution)] for the jobs of a run."""
    out = []
    for job_id, ran in _jobs(run):
        job = service.job(job_id)
        ts = (job.metrics() or {}).get("timestamps", {})
        when = ts.get("running") or ts.get("created") or job.creation_date
        out.append((job_id, ran, when))
    return out


def table(cols, file_snap):
    """Print the snapshots side by side, flagging changes > 30% against the calibration file."""
    keys = list(file_snap)
    print(f"{'':16s}" + "".join(f"{c:>16s}" for c, _ in cols))
    for k in keys:
        ref = file_snap[k]
        cells = []
        for _, snap in cols:
            v = snap.get(k)
            if v is None:
                cells.append(f"{'-':>16s}")
                continue
            flag = "*" if ref and abs(v - ref) > 0.3 * abs(ref) else " "
            cells.append(f"{v:15.4g}{flag}")
        print(f"{k:16s}" + "".join(cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("calibration")
    a = ap.parse_args()
    from datetime import datetime, timezone

    from qiskit_ibm_runtime import QiskitRuntimeService
    man = read_json(os.path.join(a.run, "manifest.json"))
    layout, name = man["layout"], man["backend"].split(":", 1)[1]
    service = QiskitRuntimeService()
    backend = service.backend(name)
    cols = [("file", snapshot_csv(a.calibration, layout))]
    print(f"{name}, layout {layout}")
    for k, (jid, _, when) in enumerate(job_times(service, a.run)):
        when = when if isinstance(when, datetime) else datetime.fromisoformat(str(when).replace("Z", "+00:00"))
        props = backend.properties(datetime=when)
        print(f"  job {k} ({jid}) ran at {when.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC; calibration in force from "
              f"{props.last_update_date.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC")
        cols.append((f"job {k}", snapshot_props(props, layout)))
    now = backend.properties(refresh=True)
    print(f"  now: calibration from {now.last_update_date.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC "
          f"({datetime.now(timezone.utc):%H:%M} UTC)")
    cols.append(("now", snapshot_props(now, layout)))
    print()
    table(cols, cols[0][1])
