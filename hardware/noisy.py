"""Noisy simulation of the hardware circuits on a Heron r2 noise model (FakeKingston calibration), with
``eigenkit.reservoir.device_click_rates``.

Exact noisy click statistics, then shot noise added analytically (as for every other result):
  1. the circuit of each window, with a barrier before each step's measurements, is compiled onto the chosen
     physical qubits and scheduled (ALAP) with the backend's gate, measure and reset durations, so every qubit
     idles exactly as on the device;
  2. each barrier becomes a saved probability vector of the read bits, and each measurement an idle of the same
     duration (the ancilla is reset right after, so collapsing it would not change the state carried forward);
  3. Aer density matrix with NoiseModel.from_backend: depolarizing + thermal relaxation on every gate, T1/T2
     relaxation on every idle period, reset errors;
  4. readout (assignment) errors applied to the saved joint probabilities, per read qubit;
  5. hardware windows: each circuit runs at most WINDOW steps from a fresh state; consecutive windows overlap by
     WASH steps, which are discarded (except in the first window): ``window_starts`` and ``stitch_windows``.
"""
from __future__ import annotations

import numpy as np
from eigenkit.reservoir import device_click_rates, stitch_windows
from eigenkit.reservoir import window_starts as _window_starts

from hardware import circuits as hc

WINDOW, WASH = 368, 50
# Best placement on FakeKingston (lowest CZ + readout error): chain s0..s5, ancillas of s1, s3, s5.
LAYOUT = [126, 125, 124, 123, 136, 143, 117, 122, 142]


def _backend():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    return FakeKingston()


def window_starts(T):
    """Starts of the hardware windows of a series of T steps (WINDOW steps, overlapping by WASH)."""
    return _window_starts(T, WINDOW, WASH)


def readout_errors(backend, layout=LAYOUT):
    """{physical qubit: (P(1|0), P(0|1))} of the read bits (s0 and the three ancillas): from the two directions
    when the device model has them (hardware/device.py), otherwise symmetric with the measure error."""
    probs = getattr(backend, "readout_probs", None)
    return {q: tuple(probs[q]) if probs else (backend.target["measure"][(q,)].error,) * 2
            for q in [layout[0]] + list(layout[6:])}


def predict(inputs, seed, tau, steps, theta, back_action, phi=None, settings=("Z", "X", "Y"), noisy=True,
            backend=None, layout=None):
    """The device prediction of each window (``DeviceClickRates``: features, package versions, circuit digests)
    and their starts."""
    from qiskit_aer.noise import NoiseModel
    backend, layout = backend or _backend(), list(layout or LAYOUT)
    circuit = hc.step_circuit(seed, tau=tau, steps=steps)
    r = hc.readout(theta, back_action, phi, settings)
    starts = window_starts(len(inputs))
    # The noise model of the backend's target, which hardware/device.py fills with the day's calibration (an IBM
    # fake backend's own noise model would keep the properties it ships with).
    kw = (dict(noise_model=NoiseModel.from_backend(backend), readout_errors=readout_errors(backend, layout)) if noisy
          else dict(noise_model=NoiseModel()))
    preds = [device_click_rates(circuit, np.asarray(inputs[s0:s0 + WINDOW], float), r, backend, layout=layout, **kw)
             for s0 in starts]
    return preds, starts


def features(inputs, seed, tau, steps, theta, back_action, phi=None, settings=("Z", "X", "Y"), noisy=True,
             backend=None, layout=None):
    """(T, features) exact click statistics of the windowed hardware circuit, with or without noise.  Default device:
    FakeKingston on LAYOUT; a device from its calibration file comes from hardware/device.py."""
    preds, starts = predict(inputs, seed, tau, steps, theta, back_action, phi, settings, noisy, backend, layout)
    return stitch_windows([p.features for p in preds], starts, len(inputs), WASH)
