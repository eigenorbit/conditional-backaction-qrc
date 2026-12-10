"""The benchmark tasks and the linear readout, shared by every experiment, from eigenkit.

Data (all length T = 1000, inputs min-max scaled to [0, 1] over that window)
    stm          i.i.d. uniform input (seed 0); recall u_{t-k}, k = 1..12
                 (``eigenkit.benchmark.short_term_memory_task``).
    narma        NARMA-10 (input u ~ U[0, 0.5], seed 0); predict y_{t+1}
                 (``eigenkit.benchmark.narma_task``).
    santafe      Santa Fe laser, competition data set A (data/santa_fe_laser.txt), first T
                 samples; predict x_{t+h}, h = 1..6 (``eigenkit.benchmark.forecast_task``).
    respiration  Santa Fe data set B: chest volume of a sleep-apnoea patient at 2 Hz
                 (data/santafe_b_respiration_2hz.txt), first T samples; predict x_{t+h}.

Scores (the notebook reports, per task)
    stm          memory capacity  MC = sum_k max(0, R^2_k)        (max 12)
    narma        max(0, R^2)
    santafe      mean over h = 1..6 of max(0, R^2_h)
    respiration  max(0, R^2) one step ahead

Readout (``eigenkit.benchmark.standardize_fit`` with ``BlockedValidation``)
    Rows t = 100 .. T-7 (100-step washout; the last 6 rows lack forecast targets).  Test =
    the last 25% of the rows.  The first 75% are cut into 20 contiguous blocks and every fifth
    block (15% of all rows) is validation, the rest training, so validation samples the whole
    training period.  Features are standardised on the training rows; features whose
    training-row standard deviation is below 1e-7 are left out; ridge regression with
    the penalty chosen per target on the validation rows from a log grid 1e-8..1e2; then refit
    on train + validation and scored on the test rows.
"""

from __future__ import annotations

import os

import numpy as np
from eigenkit.benchmark import (
    BlockedValidation,
    forecast_task,
    narma_task,
    short_term_memory_task,
    standardize_fit,
)
from eigenkit.reservoir import shot_noise as _shot_noise

from weakqrc import DATA

T = 1000
WASH = 100
HMAX = 6
KMAX = 12
ALPHAS = np.logspace(-8, 2, 11)
TASKS = ("stm", "narma", "santafe", "respiration")
_SERIES = {"santafe": "santa_fe_laser.txt", "respiration": "santafe_b_respiration_2hz.txt"}


def load_task(task, T=T):
    """(input series s_t in [0, 1], target matrix Y with one column per target)."""
    if task == "stm":
        return short_term_memory_task(T, KMAX, random_state=0)
    if task == "narma":
        return narma_task(T, random_state=0)
    if task in _SERIES:
        return forecast_task(np.loadtxt(os.path.join(DATA, _SERIES[task])), HMAX, T)
    raise ValueError(task)


def splitter(gap=0):
    """The rows of every task: washout 100, the last HMAX steps dropped, 20 blocks with
    every fifth one validation, the last 25% test.

    gap > 0 purges the rows whose targets (up to ``gap`` steps ahead) reach into the next
    validation or test block (a robustness check; every result in the notebook uses gap = 0)."""
    return BlockedValidation(washout=WASH, drop_last=HMAX, gap=gap)


def rows(T_=T, gap=0):
    """Index sets (train, val, test) into the time axis, identical for every task of length T_."""
    return splitter(gap).rows(T_)


def fit(X, Y, gap=0):
    """The validation-tuned ridge readout of ``X`` (``eigenkit.benchmark.StandardizedFit``)."""
    return standardize_fit(X, Y, splitter(gap), ALPHAS)


def readout_r2(X, Y, gap=0):
    """Test R^2 per target with the validation-tuned ridge readout (``gap``: see ``splitter``)."""
    return fit(X, Y, gap).test_r2


def val_r2(X, Y):
    """Validation R^2 per target: ridge fitted on the training rows, penalty chosen on the
    validation rows (used to pick theta, tau, ... without touching the test rows)."""
    return fit(X, Y).val_r2


def val_mse(X, Y):
    """Validation MSE of the readout fitted on the training rows, per penalty of ALPHAS and
    target: shape (len(ALPHAS), n_targets)."""
    return fit(X, Y).val_mse


def val_score(X, Y):
    """sum_targets max(0, R^2) on the validation rows (ridge fitted on train, penalty chosen on
    validation).  Used only for tuning hyperparameters of a reservoir (the classical ESN)."""
    return float(np.clip(fit(X, Y).val_r2, 0.0, None).sum())


def shot_noise(X, Ns, rng):
    """Finite-shot estimate of bit-mean features: Gaussian noise of variance f(1-f)/Ns
    (``eigenkit.reservoir.shot_noise``); ``Ns=None`` returns the exact features."""
    if Ns is None:
        return X
    return _shot_noise(X, Ns, rng)


def delay_line_features(s, m):
    """Classical reference: an ideal delay line holding the current and m past inputs."""
    F = np.zeros((len(s), m + 1))
    for k in range(m + 1):
        F[k:, k] = s[:len(s) - k]
    return F
