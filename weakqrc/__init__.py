"""Weak-measurement quantum reservoir computing with an engineered back-action.

    reservoir     Ising / gate-based reservoirs, the weak readout and its back-actions (on eigenkit)
    tasks         the benchmark series, the ridge readout and finite-shot noise
    trajectories  the shot-by-shot simulation of a run
    spreading     Pauli transfer matrices, Pauli spreading and companion channel descriptors
    esn           the classical echo-state-network baseline
    campaign      every experiment of the paper notebook, run in parallel and cached in results/
    paper         figure style and helpers that the notebook imports first
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")


def read_json(path):
    """The JSON document in ``path``."""
    with open(path) as f:
        return json.load(f)


def write_json(path, obj, **kw):
    """Write ``obj`` to ``path`` as JSON (``kw``: options of ``json.dump``, e.g. ``indent``)."""
    with open(path, "w") as f:
        json.dump(obj, f, **kw)
