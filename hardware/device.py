"""A device model from the calibration CSV that IBM Quantum publishes for each backend (the device page's
"calibration data" download): the fake backend of the same device with that day's numbers.

    T1, T2                         qubit properties
    sx / x, CZ errors and lengths  gate errors and durations (CZ pairs absent from the file get error 1, so the
                                   layout search avoids them)
    readout assignment error,      measure error and duration; the two directions P(1|0), P(0|1) are kept in
    readout length                 ``backend.readout_probs`` for the analytic readout errors of hardware/noisy.py
    init error                     reset error

NoiseModel.from_backend then gives that day's noise model (gate errors, T1/T2 relaxation during gates and idle
periods, readout errors).

    from hardware import device
    b = device.from_calibration_csv("ibm_marrakesh_calibrations_2026-10-20T13_08_54Z.csv")
"""
import csv
import os
import re


def _fake(name):
    from qiskit_ibm_runtime import fake_provider
    cls = "Fake" + name.replace("ibm_", "").capitalize()
    if not hasattr(fake_provider, cls):
        raise ValueError(f"no fake backend {cls} for {name}")
    return getattr(fake_provider, cls)()


def _num(r, key, scale=1.0, default=None):
    v = (r.get(key) or "").strip()
    return float(v) * scale if v else default


def from_calibration_csv(path, name=None):
    """Fake backend of the device named in the file name (e.g. ibm_marrakesh_calibrations_...csv), with every
    property from the CSV.  ``backend.label`` = '<device>_<date>' tags the results made with it."""
    base = os.path.basename(path)
    name = name or re.match(r"(ibm_[a-z]+)_calibrations", base).group(1)
    date = re.search(r"(\d{4}-\d{2}-\d{2})", base).group(1)
    b = _fake(name)
    t = b.target
    from qiskit.providers import QubitProperties
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    pairs = {}
    b.readout_probs = {}
    # Target.qubit_properties hands out copies: build the whole list and assign it (editing an element is lost)
    qprops = list(t.qubit_properties)
    for r in rows:                                   # an empty field keeps the fake backend's value
        q = int(r["Qubit"])
        old, m = qprops[q], t["measure"][(q,)]
        qprops[q] = QubitProperties(t1=_num(r, "T1 (us)", 1e-6, old.t1), t2=_num(r, "T2 (us)", 1e-6, old.t2),
                                    frequency=old.frequency)
        m.error = _num(r, "Readout assignment error", 1.0, m.error)
        m.duration = _num(r, "Readout length (ns)", 1e-9, m.duration)
        b.readout_probs[q] = (_num(r, "Prob meas1 prep0", 1.0, m.error), _num(r, "Prob meas0 prep1", 1.0, m.error))
        if (q,) in t["reset"]:
            t["reset"][(q,)].error = _num(r, "Init error", 1.0, t["reset"][(q,)].error)
        for g, col in (("sx", "√x (sx) error"), ("x", "Pauli-X error")):
            t[g][(q,)].error = _num(r, col, 1.0, t[g][(q,)].error)
            t[g][(q,)].duration = _num(r, "Single-qubit gate length (ns)", 1e-9, t[g][(q,)].duration)
        errs = dict(x.split(":") for x in (r.get("CZ error") or "").split(";") if ":" in x)
        lens = dict(x.split(":") for x in (r.get("Gate length (ns)") or "").split(";") if ":" in x)
        for p, e in errs.items():
            pairs[frozenset((q, int(p)))] = (float(e), float(lens.get(p, 68)) * 1e-9)
    for (u, v), ip in t["cz"].items():
        e, d = pairs.get(frozenset((u, v)), (1.0, ip.duration))
        ip.error, ip.duration = e, d
    t.qubit_properties = qprops
    for r in rows:                                   # guard: the file's T1 / T2 really are in the model
        q, t1 = int(r["Qubit"]), _num(r, "T1 (us)", 1e-6)
        if t1 is not None and abs(b.qubit_properties(q).t1 - t1) > 1e-12:
            raise RuntimeError(f"T1 of qubit {q} not applied")
    b.label = f"{name}_{date}"
    return b
