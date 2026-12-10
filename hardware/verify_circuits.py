"""Check the hardware circuits against the simulator.

[1] exact click statistics of the circuit eigenkit runs on a device (the ancilla route: CRY(theta) to an ancilla,
    the coherent conditional gate from it, the input qubit read directly or through an ancilla) on the Aer density
    matrix == the Kraus route on the carried density matrix, with the same Trotterised chain and the same read
    qubits, for the plain, damping and tilted readouts and the three measurement settings;
[2] feed-forward conditional gate == coherent conditional gate, from 4e4 shots (z-scores).  eigenkit has no
    classical control, so this check builds both circuits in Qiskit (``qiskit_circuit``).

    python -m hardware.verify_circuits
"""
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from hardware import circuits as hc

# A test instance, more Trotter steps and another theta than the experiment's.
N, SEED, TAU, STEPS, THETA = 6, 1, 3.0, 6, 5 * np.pi / 8
MON = list(hc.MONITORED)
READOUTS = hc.READOUTS


def check_exact():
    """[1]: the ancilla circuit on the Aer density matrix against the Kraus route."""
    from eigenkit.configs import QiskitAerConfig
    u = np.random.default_rng(7).uniform(0, 1, 10)
    worst = 0.0
    for direct in (False, True):
        for ba, phi in READOUTS:
            kw = dict(phi=phi, monitored=MON, direct_input=direct, tau=TAU, steps=STEPS)
            ref = hc.exact_features(u, SEED, THETA, ba, route="kraus", **kw)
            got = hc.exact_features(u, SEED, THETA, ba, provider=QiskitAerConfig(method="density_matrix"),
                                    route="ancilla", **kw)
            d = np.abs(ref - got).max()
            worst = max(worst, d)
            print(f"   {ba:18s} input read {'directly' if direct else 'weakly  '}  "
                  f"max |ancilla circuit - Kraus route| = {d:.1e}"
                  f"   (features {got.shape[1]}, steps {got.shape[0]})")
    assert worst < 1e-10, worst
    print(f"[1] exact circuit statistics == Kraus route (Trotterised chain, read qubits {MON})  "
          f"max diff {worst:.0e}  PASS")


def qiskit_circuit(inputs, J, h, tau, steps, theta, back_action, setting, monitored, phi=None, mode="coherent"):
    """The online circuit in Qiskit, for one input sequence and one measurement setting, with the conditional gate
    ``mode='coherent'`` (controlled by the ancilla before it is measured) or ``'feedforward'`` (on the measured bit,
    a dynamic circuit).  One classical register ``c{t}`` per step, one bit per read qubit."""
    def rotate(qc, q, b, inverse=False):
        ops = {"Z": [], "X": ["h"], "Y": ["sdg", "h"]}[b]
        for g in (reversed(ops) if inverse else ops):
            getattr(qc, {"sdg": "s", "h": "h"}[g] if inverse else g)(q)

    n = len(J) + 1
    s, a = QuantumRegister(n, "s"), QuantumRegister(len(monitored), "a")
    qc = QuantumCircuit(s, a)
    anc = dict(zip(sorted(monitored), a))
    dt = tau / steps
    for t, x in enumerate(inputs):
        qc.reset(s[0])
        qc.ry(2 * np.arcsin(np.sqrt(np.clip(x, 0.0, 1.0))), s[0])
        for _ in range(steps):
            for i, Ji in enumerate(J):
                qc.rzz(2 * Ji * dt, s[i], s[i + 1])
            for q in s:
                qc.rx(2 * h * dt, q)
        for q in anc:
            rotate(qc, s[q], setting)
        for q in anc:
            qc.cry(theta, s[q], anc[q])
        if mode == "coherent":
            for q in anc:
                if back_action == "amplitude_damping":
                    qc.cx(anc[q], s[q])
                elif back_action == "reset_y":
                    qc.cry(phi, anc[q], s[q])
        c = ClassicalRegister(len(anc), f"c{t}")
        qc.add_register(c)
        for k, q in enumerate(anc):
            qc.measure(anc[q], c[k])
        if mode == "feedforward" and back_action != "dephasing":
            for k, q in enumerate(anc):
                with qc.if_test((c[k], 1)):
                    if back_action == "amplitude_damping":
                        qc.x(s[q])
                    else:
                        qc.ry(phi, s[q])
        for q in anc:
            qc.reset(anc[q])
            rotate(qc, s[q], setting, inverse=True)
    return qc


def check_feedforward(shots=40000):
    """[2]: the feed-forward conditional gate against the coherent one, from ``shots`` shots."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    sim = AerSimulator()
    u = np.random.default_rng(8).uniform(0, 1, 6)
    J, h = hc.chain_params(N, SEED)
    worst = 0.0
    for ba, phi in READOUTS[1:]:
        freq = {}
        for mode in ("coherent", "feedforward"):
            qc = qiskit_circuit(u, J, h, TAU, STEPS, THETA, ba, "X", MON, phi=phi, mode=mode)
            job = sim.run(transpile(qc, sim, optimization_level=0), shots=shots, seed_simulator=11)
            counts = job.result().get_counts()
            f = np.zeros((len(u), len(MON)))
            for key, c in counts.items():
                regs = key.split()[::-1]                     # registers c0 .. c{T-1}
                for t, r in enumerate(regs):
                    f[t] += c * np.array([int(b) for b in r[::-1]])
            freq[mode] = f / shots
        p = (freq["coherent"] + freq["feedforward"]) / 2
        z = np.abs(freq["coherent"] - freq["feedforward"]) / np.sqrt(np.clip(2 * p * (1 - p) / shots, 1e-12, None))
        worst = max(worst, z.max())
        print(f"   {ba:18s} click rates coherent vs feed-forward: max |z| = {z.max():.2f} over {z.size} rates")
    assert worst < 4.5, worst
    print(f"[2] feed-forward conditional gate == coherent conditional gate ({shots} shots)  max |z| {worst:.2f}  PASS")


if __name__ == "__main__":
    check_exact()
    check_feedforward()
    print("hardware circuits verified.")
