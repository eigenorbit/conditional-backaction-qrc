"""Classical reservoir-computing baseline: an echo-state network (ESN).

A leaky tanh reservoir

    x_t = (1 - a) x_{t-1} + a tanh(W x_{t-1} + W_in s_t)

with a sparse random W rescaled to spectral radius rho and input weights drawn
from U[-sigma, sigma]; no output feedback (the tasks here are input-driven).
The weights are those of ``eigenkit.benchmark.EchoStateRegressor`` with
``init="mask"``.  The states x_t are the features, read
out with exactly the same ridge readout, rows and scores as the quantum
reservoirs (weakqrc.tasks).

Hyperparameters (rho, sigma, a) are chosen per task on the validation rows of
instance 0, then the test score is averaged over 10 random ESN instances.
"""

from __future__ import annotations

import itertools

import numpy as np
from eigenkit.benchmark import EchoStateRegressor

from weakqrc import tasks as bm

GRID = {"rho": (0.3, 0.6, 0.9, 1.2), "sigma": (0.1, 0.3, 1.0, 3.0), "a": (0.3, 0.6, 1.0)}


def esn_features(s, N, rho, sigma, a, density=0.2, seed=0):
    """The states of the network driven by ``s``, from the zero state: shape (len(s), N)."""
    net = EchoStateRegressor(
        n_nodes=N,
        spectral_radius=rho,
        density=density,
        input_scale=sigma,
        leak=a,
        washout=0,
        random_state=seed,
        init="mask",
    ).fit(s[None, :, None], np.zeros((1, len(s))))
    W, W_in = net.W_, net.W_in_[:, 0]
    x = np.zeros(N)
    X = np.empty((len(s), N))
    for t, st in enumerate(s):
        x = (1 - a) * x + a * np.tanh(W @ x + W_in * st)
        X[t] = x
    return X


def tune(task, N, seed=0):
    """Best (rho, sigma, a) on the validation rows."""
    s, Y = bm.load_task(task)
    best, arg = -np.inf, None
    for rho, sigma, a in itertools.product(*GRID.values()):
        v = bm.val_score(esn_features(s, N, rho, sigma, a, seed=seed), Y)
        if v > best:
            best, arg = v, dict(rho=rho, sigma=sigma, a=a)
    return arg


def tune_first(task, N, seed=0):
    """Best (rho, sigma, a) on the validation rows for the first target alone
    (one step ahead), the target reported for NARMA and respiration."""
    s, Y = bm.load_task(task)
    best, arg = np.inf, None
    for rho, sigma, a in itertools.product(*GRID.values()):
        X = esn_features(s, N, rho, sigma, a, seed=seed)
        mse = bm.val_mse(X, Y[:, :1]).min()
        if mse < best:
            best, arg = mse, dict(rho=rho, sigma=sigma, a=a)
    return arg


def esn_r2(task, N, seeds=range(1, 11)):
    """Per-target test R^2 averaged over ESN instances.  Hyperparameters are tuned on
    the validation rows for the reported metric: memory capacity for STM, all six
    horizons for Santa Fe, the one-step-ahead error for the other tasks."""
    hp = tune(task, N) if task in ("stm", "santafe") else tune_first(task, N)
    s, Y = bm.load_task(task)
    r2 = np.mean([bm.readout_r2(esn_features(s, N, seed=k, **hp), Y) for k in seeds], axis=0)
    return {"r2": [float(v) for v in r2], "hp": hp}
