"""Download from IBM the raw click bits of a device run whose jobs are listed in <run>/jobs.json (the run of
2026-10-20), for the shot bootstrap (hardware/bootstrap.py); a run of hardware/run_hardware.py saves its bits itself
(``pack``).  Each circuit's bits are saved to <run>/bits/circuitNN.npz as one byte per shot and step, bit k = read
bit k (s0, a1, a3, a5).  Reads only; needs the saved IBM Quantum account.

    python -m hardware.fetch_bits results/hardware_runs/<run folder>
"""
import argparse
import os

import numpy as np

from weakqrc import read_json


def encode(data, n_steps, k=4):
    """(n_steps, shots) uint8 from SamplerV2 data with registers c0..c{n-1}: bit i of each byte = read bit i."""
    out = None
    for t in range(n_steps):
        bits = getattr(data, f"c{t}").to_bool_array(order="little")            # (shots, k)
        b = (bits.astype(np.uint8) << np.arange(k, dtype=np.uint8)).sum(1).astype(np.uint8)
        if out is None:
            out = np.empty((n_steps, len(b)), dtype=np.uint8)
        out[t] = b
    return out


def pack(clicks):
    """(n_steps, shots) uint8 from the clicks of one circuit, (shots, n_steps, k): bit i of each byte = read bit i."""
    c = np.asarray(clicks, dtype=np.uint8)
    return (c << np.arange(c.shape[-1], dtype=np.uint8)).sum(-1).astype(np.uint8).T


def decode(B, k=4):
    """(n_steps, shots, k) bool from the encoded bytes."""
    return ((B[..., None] >> np.arange(k, dtype=np.uint8)) & 1).astype(bool)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    a = ap.parse_args()
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    keys = read_json(os.path.join(a.run, "manifest.json"))["circuits"]
    out = os.path.join(a.run, "bits")
    os.makedirs(out, exist_ok=True)
    for rec in read_json(os.path.join(a.run, "jobs.json")):
        res = service.job(rec["job_id"]).result()
        for i, n, pub in zip(rec["circuits"], rec["n_steps"], res):
            p = os.path.join(out, f"circuit{i:02d}.npz")
            if keys[i]["readout"] == "calibration":
                np.savez_compressed(p, cal=pub.data.cal.to_bool_array(order="little"))
            else:
                np.savez_compressed(p, bits=encode(pub.data, n))
        print(f"  job {rec['job_id']}: saved the bits of circuits {rec['circuits']}", flush=True)
    print(f"done: {len(os.listdir(out))} files in {out}")
