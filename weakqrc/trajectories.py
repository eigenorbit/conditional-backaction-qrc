"""Shot-by-shot simulation of the weak-readout reservoir, as on hardware (``eigenkit.reservoir.record_clicks``).

Every shot runs the whole input series as one pure-state trajectory:
  - the input qubit is reset by a measurement (its outcome discarded) and prepared in the next input state;
  - the reservoir evolves;
  - each read qubit takes one Kraus operator of the readout with its probability: a click (sin^2(theta/2) P1 in
    all) leaves it in |1> and fires the back-action gate, no click applies A0 = |0><0| + cos(theta/2) |1><1|; the
    controls fire their gate as their Kraus operators say.
The features are the click rates averaged over the shots, so the single and pair rates of a step come from the
same records.  With many shots they tend to the exact features of ``reservoir.WeakReadoutReservoir`` (the
outcome-averaged channel), which is what the analytic shot-noise model (``tasks.shot_noise``) perturbs.

The cached ``results/sampled_check.json`` was made with an earlier sampler, which draws the same statistics with
its random numbers in another order.
"""
import numpy as np
from eigenkit.reservoir import record_clicks

from weakqrc import reservoir as aq


def features(res, u, theta, back_action, phi=None, shots=10 ** 4, settings=("Z", "X", "Y"), rng=None):
    """(T, settings x (n + n(n-1)/2)) sampled click rates of every qubit, read every step (all qubits monitored).
    ``res``: the reservoir (an eigenkit block or a unitary matrix); ``rng``: a generator or a seed."""
    r = aq.WeakReadoutReservoir(res, theta, back_action, settings, phi)
    clicks = record_clicks(r.circuit, np.asarray(u, float), r.readout, shots=shots, random_state=rng)
    return r.readout.click_frequencies(clicks, r.n)
