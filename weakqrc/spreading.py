"""Average Pauli spreading G_P of a channel, and closed forms for the back-actions.

The Pauli transfer matrix and the descriptors come from eigenkit
(``pauli_transfer_matrix``, ``pauli_spreading``, ``operator_transport``,
``non_unitality``); the closed forms below are the paper's.

Definition (Pauli-space spreading discussion note, after Domingo, Carlo & Borondo
2023): for an n-qubit channel E with Pauli transfer matrix

    R_ij = 2^-n Tr[P_i E(P_j)],
    q_{i|j} = |R_ij|^2 / sum_k |R_kj|^2,
    G_P(E) = 4^-n sum_j [ 1 / sum_i q_{i|j}^2  -  1 ].

G_P = 0 when every Pauli string is mapped to a single Pauli string (up to scale);
G_P > 0 when the channel branches Pauli strings into several directions.

Closed forms used in the notebook (p = sin^2(theta/2) is the meter strength):

    dephasing (V = I)                 G_P = 0
    amplitude damping (V = X)         G_P = p^2 / (2 (1 + p^4))
    tilted reset (V = R_y(phi))       G_P = [N(1, p(1-cos phi)/2, p sin(phi)/2)
                                             + N(1 - p sin^2(phi/2), p sin(phi)/2) - 2] / 4
    with N(w) = (sum_k w_k^2)^2 / sum_k w_k^4 the effective number of Pauli strings.
"""

from __future__ import annotations

import numpy as np
from eigenkit.reservoir import (
    non_unitality as _non_unitality,
    operator_transport,
    pauli_spreading,
    pauli_transfer_matrix,
)


def ptm(channel, n):
    """Pauli transfer matrix (4^n x 4^n) of a linear map ``channel`` on 2^n x 2^n matrices
    (strings numbered in base 4, digits I, X, Y, Z, qubit 0 the most significant)."""
    return pauli_transfer_matrix(channel, n_qubits=n)


def spreading(R, tol=1e-14):
    """Average Pauli spreading G_P from a PTM (columns = input Pauli strings)."""
    return pauli_spreading(R, tol)


# --------------------------------------------------------------------- #
# Closed forms
# --------------------------------------------------------------------- #
def _neff(w):
    w2 = np.asarray(w, float) ** 2
    return w2.sum() ** 2 / (w2 ** 2).sum()


def gp_amplitude_damping(p):
    """The closed form of G_P for one-qubit amplitude damping of strength ``p``."""
    return p ** 2 / (2 * (1 + p ** 4))


def gp_tilted(p, phi):
    """Single-qubit tilted reset V = R_y(phi) (or R_x(phi)) after a click:
    Phi(I) = I + (p/2)[(1 - cos phi) Z - sin phi X],
    Phi(Z) = (1 - p sin^2(phi/2)) Z + (p/2) sin phi X,  Phi(X), Phi(Y) = sqrt(1-p) (X, Y).
    phi = pi gives the amplitude-damping value."""
    cols = [[1.0, p / 2 * (1 - np.cos(phi)), p / 2 * np.sin(phi)],
            [1 - p * np.sin(phi / 2) ** 2, p / 2 * np.sin(phi)]]
    return sum(_neff(c) - 1 for c in cols if np.any(np.abs(c) > 1e-14)) / 4


# --------------------------------------------------------------------- #
# Companion descriptors (same PTM)
# --------------------------------------------------------------------- #
def transport(R, n, tol=1e-14):
    """Operator transport between qubits: for each non-identity input string, the
    fraction of output weight on strings that no longer cover the input's support
    (the information has left at least one of its original qubits); averaged over
    inputs.  Zero for any product of single-qubit channels, e.g. dephasing or AD.  ``n`` is
    unused (kept for the callers)."""
    return operator_transport(R, tol)


def non_unitality(R):
    """|| E(I)/2^n - I/2^n || in Pauli coefficients: how far the channel moves the
    maximally mixed state (0 for unital channels; contraction towards a fixed point)."""
    return _non_unitality(R)
