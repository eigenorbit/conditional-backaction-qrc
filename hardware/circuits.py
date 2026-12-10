"""The hardware experiment, built from eigenkit: the weak-readout Ising reservoir with a back-action gate
conditioned on each ancilla click (plain readout, damping readout, tilted reset).

One input step, for one measurement setting b in {Z, X, Y}:
  1. reset the input qubit s0 and encode s_t:  RY(2 arcsin sqrt(s_t)) |0> = sqrt(1-s)|0> + sqrt(s)|1>;
  2. evolve: first-order Trotterisation of the nearest-neighbour Ising chain (``weakqrc.reservoir.trotter``
     with ``couplings='chain'``), [ prod_i exp(-i J_i Z_i Z_{i+1} dt) . prod_q exp(-i h X_q dt) ]^steps;
  3. rotate every read qubit into the frame of b (I, H, or Sdg then H);
  4. weak read of each read qubit q but s0: CRY(theta) from q onto its ancilla (a click comes only from |1>);
  5. the back-action gate V on q controlled by the ancilla, before the ancilla is measured (coherent);
     V = none (plain), RY(pi) (damping), RY(phi) (tilted reset);
  6. measure the ancillas and s0 (read directly: it is written again at the next step, so its back-action
     never matters), reset the ancillas, rotate the read qubits back.

eigenkit builds this circuit (``WeakReadout`` with ``direct_qubits=(0,)``, its ancilla route), runs it on a
device (``submit_clicks``), predicts it with the device's noise (``device_click_rates``) and gives its exact
click statistics from the density matrix (the Kraus route).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from eigenkit.core.circuit import Circuit
from eigenkit.reservoir import Rolling, measure_reservoir

from weakqrc import reservoir as aq

N, TAU, STEPS = 6, 3.0, 3
MONITORED = (0, 1, 3, 5)
#: The three readouts of the experiment, (back_action, phi).
READOUTS = (("dephasing", None), ("amplitude_damping", None), ("reset_y", np.pi / 2))


def chain_params(n, seed):
    """J_{i,i+1} and h of reservoir instance ``seed`` (couplings='chain')."""
    p = aq.ising_params(n, seed, "chain")
    return [p["J"][(i, i + 1)] for i in range(n - 1)], p["h"]


def step_circuit(seed, provider="numpy", tau=TAU, steps=STEPS, n=N):
    """One input step: the amplitude encoding of s0, then the Trotterised chain of instance ``seed``."""
    return Circuit(aq.step_spec(aq.trotter(n, tau, steps, seed, "chain")), None, provider)


def readout(theta, back_action, phi=None, settings=("Z", "X", "Y"), monitored=MONITORED, direct_input=True):
    """The weak readout of the experiment: the qubits ``monitored``, s0 read directly if ``direct_input``."""
    direct = (0,) if direct_input and (monitored is None or 0 in monitored) else ()
    return aq.readout(back_action, theta, phi, settings, monitored, direct)


def exact_features(inputs, seed, theta, back_action, phi=None, settings=("Z", "X", "Y"), monitored=MONITORED,
                   direct_input=True, tau=TAU, steps=STEPS, provider="numpy", route="auto"):
    """Exact (no shot noise) features of the experiment: (T, settings x (k + k(k-1)/2)).  ``provider`` and
    ``route`` choose how: the Kraus route on the carried density matrix of "numpy" by default, or the ancilla
    circuit on a density-matrix simulator (``QiskitAerConfig(method="density_matrix")``, ``route="ancilla"``)."""
    r = replace(readout(theta, back_action, phi, settings, monitored, direct_input), route=route)
    X, _ = measure_reservoir(step_circuit(seed, provider, tau, steps), Rolling(input_reset=True),
                             np.asarray(inputs, float).reshape(1, -1, 1), np.zeros(0), features=r)
    return X[0]
