"""The reservoirs and the weak readout of the paper, built from eigenkit.

Reservoir (analog)
------------------
Transverse-field Ising model, the "optimal" parameter choice of Domingo et al., Phys. Rev. E 106,
L043301 (2022)::

    H = sum_{i<j} J_ij Z_i Z_j + h sum_i X_i
    Js ~ N(0.75, 0.1)          (one draw per reservoir instance)
    J_ij ~ U[-Js/2, Js/2]
    h = 0.1 * Js               (h/Js = 0.1 is fixed)

All-to-all couplings by default; ``couplings='chain'`` keeps only the nearest-neighbour
J_{i,i+1} of an open chain (the hardware layout).  Each input step evolves the register
*exactly* for a time ``tau``, ``U = exp(-i H tau)`` (``eigenkit.reservoir.RandomHamiltonian``
with a scale drawn per instance).  The gate-based reservoirs are its first-order Trotter
circuit (the same Hamiltonian in ``steps`` steps) and the random G3 circuits of Domingo et
al. (``g3``).

Register and input
------------------
``n`` qubits; qubit 0 is the input node, qubits 1..n-1 carry the memory and are never
reset.  At every step the input node is reset and prepared in the amplitude encoding
``|psi(s)> = sqrt(1-s)|0> + sqrt(s)|1>`` (s in [0, 1]): ``AngleEncoding(1, "RY",
angle="population")`` with ``Rolling(input_reset=True)``.  Qubit ordering is big-endian:
qubit k is the k-th tensor factor.

Weak readout (``eigenkit.reservoir.WeakReadout``)
-------------------------------------------------
After the evolution every read qubit i is coupled to an ancilla by ``CR_y(theta)`` and the
ancilla is measured.  On qubit i this is the Kraus pair

    A0 = |0><0| + cos(theta/2)|1><1|,      A1 = sin(theta/2) |1><1|,

and the recorded bit (a click) has P(b_i = 1) = sin^2(theta/2) <P1_i>.  After a click a gate
V acts on the qubit, so the outcome-averaged map is  rho -> A0 rho A0^dag + V A1 rho A1^dag V^dag.

Back-actions (``back_action``):

``'dephasing'``          V = I, the plain readout: coherences shrink by cos(theta/2).
``'amplitude_damping'``  V = R_y(pi), the damping readout (measure and reset): damping towards
                         |0> with gamma = sin^2(theta/2).
``'reset_y'``            V = R_y(phi), the tilted reset: phi = 0 is the plain readout,
                         phi = pi the damping readout; in between the click resets the qubit
                         to a tilted state.  Populations forget at rate
                         sin^2(theta/2) sin^2(phi/2) per read.
``'reset_x'``            V = R_x(phi): the same, tilting towards Y instead of X.
``'reset_mix'``          control: after a click, X with probability sin^2(phi/2) (no
                         coherence; same population-forgetting rate as the tilts).
``'random_y'``           control: R_y(phi) fired at random with probability
                         q = sin^2(theta/2)/2, ignoring the outcome (unital).
``'always_y'``           control: R_y(phi) after every read, click or not (a unitary, i.e. a
                         different reservoir read with the plain readout).

The controls are ``Control``, a ``WeakReadout`` with these Kraus operators.

Readout settings: each basis b in {Z, X, Y} is a separate run of the experiment with its
own reservoir state; qubits are rotated into the b frame before the meter (H for X,
H S^dag for Y), so the back-action acts along b.  Features per setting: the click rates of
the read qubits and the joint click rates of their pairs (6 + 15 for six read qubits).

The plain reservoir (``plain_features_gates``) has no measurement disturbance: it reads the
same quantities from the exact state, with device noise after every gate.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

import numpy as np
from eigenkit.core import assemble
from eigenkit.core.blocks import AngleEncoding, QubitUnitary
from eigenkit.core.builder import CircuitBuilder
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import Gate
from eigenkit.reservoir import (
    RandomHamiltonian,
    Rolling,
    WeakReadout,
    echo_state_distance,
    measure_reservoir,
)
from eigenkit.reservoir import purity_trace as _purity_trace
from scipy.stats import norm

# --------------------------------------------------------------------- #
# Single-qubit matrices (the notebook's figures)
# --------------------------------------------------------------------- #
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.diag([1.0, -1.0]).astype(complex)
H2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
SDG = np.diag([1, -1j]).astype(complex)
BASIS_ROT = {"Z": I2, "X": H2, "Y": H2 @ SDG}       # r_b with r_b sigma^b r_b^dag = Z


def ry(phi):
    """The one-qubit rotation R_y(phi)."""
    c, s = np.cos(phi / 2.0), np.sin(phi / 2.0)
    return np.array([[c, -s], [s, c]], dtype=complex)


def kron_all(mats):
    """The tensor product of ``mats``, the first one the most significant."""
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


# --------------------------------------------------------------------- #
# Readouts
# --------------------------------------------------------------------- #
TILTED_BACK_ACTIONS = ("reset_y", "reset_x", "reset_mix", "random_y", "always_y")
CONTROLS = ("reset_mix", "random_y", "always_y")
BACK_ACTIONS = ("dephasing", "amplitude_damping") + TILTED_BACK_ACTIONS


def meter_kraus(theta):
    """(A0, A1) of the bare CR_y(theta) meter on one qubit."""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.diag([1.0, c]).astype(complex), np.diag([0.0, s]).astype(complex)


@dataclass(frozen=True)
class Control(WeakReadout):
    """A control readout (``reset_mix``, ``random_y``, ``always_y``): the bare CR_y(theta)
    meter with an action that is not a gate conditioned on the click (see the module
    docstring)."""

    control: str = "always_y"

    def kraus(self):
        A0, A1 = meter_kraus(self.theta)
        if self.control == "reset_mix":
            r = math.sin(self.phi / 2) ** 2
            return [A0, math.sqrt(1 - r) * A1, math.sqrt(r) * X2 @ A1]
        if self.control == "random_y":
            q = math.sin(self.theta / 2) ** 2 / 2
            V = ry(self.phi)
            return [math.sqrt(1 - q) * A0, math.sqrt(1 - q) * A1,
                    math.sqrt(q) * V @ A0, math.sqrt(q) * V @ A1]
        if self.control == "always_y":
            V = ry(self.phi)
            return [V @ A0, V @ A1]
        raise ValueError(self.control)

    def clicking_operators(self):
        """The operators of ``kraus()`` that record a click: those with A1."""
        return {"reset_mix": (False, True, True), "random_y": (False, True, False, True),
                "always_y": (False, True)}[self.control]


@dataclass(frozen=True)
class PlainRead(WeakReadout):
    """The plain readout of a gate-based device: P(1) and P(1, 1) of the read qubits in each
    basis, with no back-action (theta = pi gives the weight 1)."""

    def kraus(self):
        return [I2]


def readout(back_action, theta, phi=None, settings=("Z", "X", "Y"), monitored=None, direct=()):
    """The ``WeakReadout`` of a back-action: the read of the qubits ``monitored`` (default:
    all) in each basis of ``settings``; the qubits ``direct`` are read projectively, without a
    meter (the input qubit on hardware, which the next step writes again)."""
    if back_action not in BACK_ACTIONS:
        raise ValueError(f"unknown back_action {back_action!r}")
    if back_action in TILTED_BACK_ACTIONS and phi is None:
        raise ValueError(f"{back_action!r} needs phi")
    kw = dict(qubits=None if monitored is None else tuple(sorted(monitored)),
              measurement_bases=tuple(settings), direct_qubits=tuple(direct))
    if back_action in CONTROLS:
        return Control(float(theta), float(phi), control=back_action, **kw)
    angle, axis = {"dephasing": (0.0, "y"), "amplitude_damping": (math.pi, "y"),
                   "reset_y": (phi, "y"), "reset_x": (phi, "x")}[back_action]
    return WeakReadout(float(theta), float(angle), axis, **kw)


def single_qubit_kraus(back_action, theta, phi=None):
    """The one-qubit Kraus operators of a read with ``back_action``: [A0, V A1] for a gate
    back-action, the control's operators otherwise."""
    return readout(back_action, theta, phi).kraus()


# --------------------------------------------------------------------- #
# Reservoirs (eigenkit blocks)
# --------------------------------------------------------------------- #
def _ising_family(n, tau, steps=None, couplings="all", h_over_Js=0.1):
    pairs = None if couplings == "all" else [(i, i + 1) for i in range(n - 1)]
    return RandomHamiltonian({"ZZ": (-0.5, 0.5), "X": h_over_Js}, tau, n, steps, 1, pairs,
                             scale=norm(0.75, 0.1))


def ising(n, tau, seed, couplings="all", h_over_Js=0.1):
    """Exact evolution exp(-i H tau) of Ising instance ``seed`` (a ``QubitUnitary``)."""
    return _ising_family(n, tau, None, couplings, h_over_Js).sample(random_state=seed)


def trotter(n, tau, steps, seed, couplings="all", h_over_Js=0.1):
    """Digital version of the analog reservoir: first-order Trotterisation of
    exp(-i H tau) for the same Ising instance, ``steps`` steps of dt = tau / steps, each
    exp(-i J_ij Z_i Z_j dt) on every pair, then exp(-i h X_q dt) on every qubit."""
    return _ising_family(n, tau, steps, couplings, h_over_Js).sample(random_state=seed)


def ising_params(n, seed, couplings="all", h_over_Js=0.1):
    """The draws of Ising instance ``seed``: {'Js', 'h', 'J': {(i, j): J_ij}}."""
    terms = _ising_family(n, 1.0, None, couplings, h_over_Js).hamiltonian_terms(seed)
    J = {tuple(i for i, p in enumerate(s) if p == "Z"): float(c) for c, s in terms if "Z" in s}
    h = next(float(c) for c, s in terms if "X" in s)
    return {"Js": h / h_over_Js if h_over_Js else None, "h": h, "J": J}


def g3_draws(n, depth, seed):
    """[(gate, qubits), ...] of the random G3 circuit (CNOT, H, T) of instance ``seed``: each
    gate is drawn uniformly from {CNOT, H, T}, then its qubits uniformly.  The random calls
    (Python's ``random`` and numpy's legacy ``RandomState``) are those of the code of
    Domingo et al. (2022), so the circuits are identical.  Input node = qubit 0."""
    py, rng = random.Random(seed), np.random.RandomState(seed)
    gates = []
    for _ in range(depth):
        g = py.sample(["CNOT", "H", "T"], 1)[0]
        if g == "CNOT":
            c, t = rng.choice(n, 2, replace=False)
            gates.append(("cx", (int(c), int(t))))
        else:
            gates.append((g.lower(), (py.sample(range(n), 1)[0],)))
    return gates


def g3(n, depth, seed):
    """The G3 circuit of instance ``seed`` as an eigenkit block.  eigenkit's T is RZ(pi/4),
    diag(1, e^{i pi/4}) up to a global phase, which no feature sees."""
    qc = CircuitBuilder(n)
    for gate, qs in g3_draws(n, depth, seed):
        if gate == "cx":
            qc.cnot(*qs)
        elif gate == "h":
            qc.h(*qs)
        else:
            qc.rz(math.pi / 4, *qs)
    return qc.to_block()


def reservoir(cfg):
    """The reservoir of a configuration: family 'ising' (default), 'ising_chain', 'trotter'
    (tau, steps) or 'g3' (depth)."""
    fam, n, seed = cfg.get("family", "ising"), cfg["n"], cfg["seed"]
    if fam == "g3":
        return g3(n, cfg["depth"], seed)
    if fam == "trotter":
        return trotter(n, cfg["tau"], cfg["steps"], seed)
    return ising(n, cfg["tau"], seed, "chain" if fam == "ising_chain" else "all")


def unitary(block, n):
    """The matrix of a noiseless reservoir block on ``n`` qubits."""
    if isinstance(block, QubitUnitary):
        return np.asarray(block.unitary, dtype=complex)
    spec = assemble([block])
    if spec.n_qubits != n:
        raise ValueError(f"the block acts on {spec.n_qubits} qubits, not {n}")
    circuit = Circuit(spec, None, "numpy")
    eye = np.eye(2 ** n, dtype=complex)
    return np.stack([circuit.statevector(np.zeros(0), initial_state=e) for e in eye], axis=1)


def _block(res):
    """A block, or a unitary matrix made a ``QubitUnitary``."""
    if isinstance(res, np.ndarray):
        n = int(round(np.log2(res.shape[0])))
        return QubitUnitary(res, wires=tuple(range(n)))
    return res


def step_spec(res):
    """One input step: the amplitude encoding on qubit 0, then the reservoir."""
    return assemble([AngleEncoding(1, "RY", angle="population"), _block(res)])


def _features(spec, read, u):
    u = np.asarray(u, float).ravel()
    X, _ = measure_reservoir(Circuit(spec, None, "numpy"), Rolling(input_reset=True),
                             u.reshape(1, -1, 1), np.zeros(0), features=read)
    return X[0]


# --------------------------------------------------------------------- #
# The weak-readout reservoir
# --------------------------------------------------------------------- #
class WeakReadoutReservoir:
    """Reservoir ``res`` (one input step: an eigenkit block or a unitary matrix) read weakly
    every step, with a chosen back-action."""

    def __init__(self, res, theta=1.0, back_action="dephasing", settings=("Z", "X", "Y"), phi=None,
                 monitored=None, direct=()):
        """monitored: the qubits that are read (default: all).  Unread qubits get no
        back-action, and the features are the click rates of the read qubits and the joint
        click rates of their pairs.  direct: read qubits read projectively, without a meter."""
        self.spec = step_spec(res)
        self.n = self.spec.n_qubits
        self.theta, self.back_action, self.settings, self.phi = float(theta), back_action, tuple(settings), phi
        self.readout = readout(back_action, theta, phi, settings, monitored, direct)

    @property
    def circuit(self):
        """The step circuit on eigenkit's ``"numpy"`` provider."""
        return Circuit(self.spec, None, "numpy")

    def back_act(self, rho):
        """The outcome-averaged post-measurement map of one full readout, in the first
        setting's frame (the lab frame for Z)."""
        return self.readout.back_act(np.asarray(rho)[None], self.settings[0])[0]

    def features(self, u):
        """Feature matrix (T, n_features) for the input sequence u in [0, 1]."""
        return _features(self.spec, self.readout, u)

    def purity(self, u, qubits=None):
        """Mean purity of ``qubits`` (default: the memory qubits 1..n-1) after the read of
        each step: shape (len(settings), T)."""
        return _purity_trace(self.circuit, np.asarray(u, float), self.readout, qubits)

    def echo(self, u, seed=0):
        """Echo-state test: at each step, the largest feature difference (over every feature
        and setting) between two runs that start from different random states and see the
        same input; shape (T,).

        For each setting in turn, two states A A^dag / Tr with A complex Gaussian are drawn
        in that setting's frame and turned to the lab frame (eigenkit's default draws them
        in the lab frame; this keeps the cached results)."""
        rng = np.random.default_rng(seed)
        d = 2 ** self.n
        states = np.empty((2, len(self.settings), d, d), dtype=complex)
        for b, basis in enumerate(self.settings):
            R = kron_all([BASIS_ROT[basis]] * self.n)
            for k in range(2):
                A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                r = A @ A.conj().T
                states[k, b] = R.conj().T @ (r / np.trace(r)) @ R
        return echo_state_distance(self.circuit, np.asarray(u, float), self.readout, states)


# --------------------------------------------------------------------- #
# Device noise the way hardware applies it
# --------------------------------------------------------------------- #
def noise_kraus_fraction(kind, lam):
    """Kraus operators of one-qubit noise of *decay fraction* ``lam`` in [0, 1]:

        amplitude damping  the excited population decays by lam           (T1 relaxation)
        dephasing          coherences are multiplied by 1 - lam            (T2 dephasing)
        depolarizing       the whole Bloch vector is multiplied by 1 - lam

    Continuous-time noise with rate gamma over a time t has lam = 1 - exp(-gamma t)."""
    if kind == "amplitude_damping":
        return [np.diag([1.0, np.sqrt(1 - lam)]).astype(complex),
                np.sqrt(lam) * np.array([[0, 1], [0, 0]], dtype=complex)]
    if kind == "dephasing":                       # Z with probability lam / 2
        return [np.sqrt(1 - lam / 2) * I2, np.sqrt(lam / 2) * Z2]
    if kind == "depolarizing":                    # each Pauli with probability lam / 4
        p = 3 * lam / 4
        return [np.sqrt(1 - p) * I2] + [np.sqrt(p / 3) * P for P in (X2, Y2, Z2)]
    raise ValueError(kind)


def noisy_step_spec(res, kind, lam):
    """One input step with noise of decay fraction ``lam`` after every reservoir gate on each
    qubit it acts on (not after the encoding): a one-qubit ``Channel`` per qubit."""
    spec = step_spec(res)
    if lam <= 0:
        return spec
    data = tuple(tuple(tuple(complex(v) for v in row) for row in K) for K in noise_kraus_fraction(kind, lam))
    gates = list(spec.gates[:1])
    for gate in spec.gates[1:]:
        gates.append(gate)
        gates += [Gate(name="Channel", qubits=(q,), data=data) for q in gate.qubits]
    return replace(spec, gates=tuple(gates))


def plain_features_gates(res, u, kind, lam, settings=("Z", "X", "Y")):
    """Gate-based device: after every gate, noise with decay fraction ``lam`` (the
    campaign's ``rate``) acts on each qubit the gate touched.  Exact plain readout; shot
    noise added afterwards."""
    return _features(noisy_step_spec(res, kind, lam), PlainRead(math.pi, measurement_bases=tuple(settings)), u)
