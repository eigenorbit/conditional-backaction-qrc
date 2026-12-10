# Shaping measurement back-action in online quantum reservoir computing

[![arXiv](https://img.shields.io/badge/arXiv-2612.15267-b31b1b.svg)](https://arxiv.org/abs/2612.15267)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![eigenkit 1.4.0](https://img.shields.io/badge/eigenkit-1.4.0-6f42c1.svg)](https://pypi.org/project/eigenkit/1.4.0/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

Code of the paper "Shaping measurement back-action in online quantum reservoir computing"
([arXiv:2612.15267](https://arxiv.org/abs/2612.15267)).

Online quantum reservoir computing reads a running quantum reservoir weakly at every input step: each
qubit is coupled to an ancilla and only the ancilla is measured. In the plain weak readout the
back-action is phase damping, which drives the memory qubits towards the fully mixed state; at a
realistic shot budget their signal then sinks below the shot noise.

Here a single-qubit gate is applied to a qubit **only when its ancilla clicks**. A click leaves the
qubit in |1⟩, so the gate chooses where the click resets it, to R_y(φ)|1⟩: a *tilted reset*. φ = 0 is
the plain readout and φ = π is measure-and-reset (amplitude damping). At 10⁴ shots the tilt φ = π/2
gives 2.5 times the memory of the plain readout. The conditioned gate re-purifies the memory qubits at
every read, which no unconditioned gate can, and spreads the information into coherences.

This repository holds the paper's reservoirs and readouts (on the eigenkit library), every experiment with
its cached results, the paper notebook, and the experiment on IBM Heron hardware.

## Contents

| path | what |
|---|---|
| `back-action as good noise.ipynb` | the paper notebook, in the order of the paper: the protocol, one read on one qubit (with a numerical check of every formula), the setup, Figs. 2–4, Table 1 and Appendices A–D. Runs in about a minute from the cached results. |
| `weakqrc/reservoir.py` | the reservoirs and readouts of the paper, built from eigenkit: Ising and gate-based reservoirs, the weak readout, its back-actions and the controls |
| `weakqrc/tasks.py` | the four tasks (STM, NARMA-10, Santa Fe laser, respiration), the ridge readout, finite-shot noise, from eigenkit |
| `weakqrc/trajectories.py` | the shot-by-shot simulation of a run (eigenkit's `record_clicks`) |
| `weakqrc/spreading.py` | Pauli transfer matrices, Pauli spreading and other channel descriptors (from eigenkit), and their closed forms |
| `weakqrc/esn.py` | the classical baseline, an echo-state network |
| `weakqrc/campaign.py` | every experiment of the notebook: definitions, parallel runner, cache |
| `weakqrc/paper.py` | what the notebook imports first: figure style, the readouts compared, the choice of settings on validation, plotting helpers |
| `hardware/` | the experiment's reservoir and readout, their check against the simulator, the Heron r2 noisy simulation (eigenkit's `device_click_rates`), instance selection, submission (`submit_clicks`) and analysis |
| `results/` | cached results (see below) |
| `data/` | the two real series (see `data/README.md`) and device calibration files |

## Setup

Python ≥ 3.11 (tested with 3.13).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The simulator is the eigenkit library; `requirements.txt` installs it.

Run everything from the repository root; scripts are run as modules (`python -m ...`).

## Reproducing the results

The notebook reads the cached results and runs as is. To recompute an experiment, delete its file in
`results/` and run it again, for example

```bash
python -m weakqrc.campaign --list
python -m weakqrc.campaign --run readouts --workers 16
```

Each experiment is a list of units (one reservoir, readout, read strength and instance each), stored as
`results/<experiment>-<hash>.json`. The hash fingerprints the full list of configurations, so a changed
experiment never silently reuses old results. Units are cached one by one in `results/parts/` while an
experiment runs, so an interrupted run resumes where it stopped.

| experiment | what it holds | used in |
|---|---|---|
| `readouts` | analog Ising reservoir (6 qubits), every single-qubit readout, θ × τ grid, 10 instances | Fig. 2, Table 1, Fig. A1 |
| `readouts_respiration` | the same on the respiration series | Fig. A1 |
| `fixed_gate` | control: the same R_y(φ) after every read, click or not | Figs. 2, A1 |
| `size` | registers of 4, 5, 7 and 8 qubits | Fig. A2 |
| `circuits`, `circuits_deep` | gate-based reservoirs: random G3 circuits (20–2000 gates) and the Trotterised Ising circuit | Fig. 3 |
| `circuits_tau3` | the analog Ising reservoir and its Trotter circuit at τ = 3 | Fig. 3 |
| `chain` | the hardware-like nearest-neighbour chain, all or four read qubits | instance choice, `hardware/` |
| `esn.json`, `purity_trace.json`, `sampled_check.json` | ESN baseline, purity of the memory qubits along a run, shot-by-shot simulation | Figs. A1, 2(f), App. D |

Figure numbers are the paper's. Earlier analyses that the paper does not use are kept in `results/` too:
`descriptors`, `circuits_fixed_gate`, `circuits_axis`, `per_basis`, `gate_noise`, `gate_noise_depth` and
`reservoir_mixing.json`.

Check of the hardware circuits against the simulator:

```bash
python -m hardware.verify_circuits
```

## The hardware experiment

STM on a 6-qubit nearest-neighbour Ising chain (τ = 3, 3 Trotter steps): the input qubit is read
directly and memory qubits 1, 3, 5 through their own ancillas, with the plain, damping and tilted
readouts. The conditional gate is applied coherently (controlled by the ancilla before it is measured),
which is equivalent to feed-forward and costs no extra CZ. The 1000-step series is split into 368-step
windows overlapping by 50 steps: 27 circuits plus 2 readout-calibration circuits.

```bash
python -m hardware.select_instance                    # choose the instance on validation -> results/hardware_instances.json
python -m hardware.run_noisy --run --seeds 12         # exact click statistics, Heron r2 noise model -> results/hardware_noisy/
python -m hardware.run_hardware --backend heron-noise --schedule alap   # sampled rehearsal of the job
```

On the day of the device run, with the device's calibration file (IBM Quantum Platform, device page) in
`data/calibrations/`: predict each candidate layout with that day's noise model, choose the layout on validation,
then submit on it (needs a saved IBM Quantum account) and compare with the prediction.

```bash
python -m hardware.run_noisy --run --calibration data/calibrations/<file>.csv --tasks stm --seeds 12 --layout <q0,...,q8>
python -m hardware.run_hardware --backend ibm:<device> --schedule alap --layout <q0,...,q8> --dry-run
python -m hardware.run_hardware --backend ibm:<device> --schedule alap --layout <q0,...,q8>
python -m hardware.run_hardware --backend ibm:<device> --schedule alap --retrieve           # if interrupted
python -m hardware.analyse results/hardware_runs/ibm_<device>_alap_seed12 --compare noisy --tag _<device>_<date>_<layout>
python -m hardware.check_drift results/hardware_runs/ibm_<device>_alap_seed12 data/calibrations/<file>.csv   # the device's calibrations during the run
```

The circuits are compiled with a barrier before each step's measurements and an explicit ALAP schedule, without
dynamical decoupling (both choices are explained in `hardware/run_hardware.py`). `run_hardware.py` submits each
readout as one eigenkit run, a job per window and setting; the run of 20 October was submitted by the code
before eigenkit, as three jobs in one Batch, every readout and setting interleaved within a window.

`results/hardware_runs/` holds the device run (`ibm_ibm_marrakesh_alap_seed12`, 20 October 2026: STM memory 0.90 for
the tilted reset, 0.71 for amplitude damping, 0.01 for phase damping; the prediction from that day's calibration
is 1.61 / 1.10 / 0.16) and the sampled rehearsals (`aer-ideal`: noiseless; `heron-noise_alap`: Heron r2 noise model,
scheduled circuits).

## Citation

```bibtex
@misc{domingo2026shaping,
  title         = {Shaping measurement back-action in online quantum reservoir computing},
  author        = {Domingo, Laia and Tsurkan, Olga and Sagingalieva, Asel},
  year          = {2026},
  eprint        = {2612.15267},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2612.15267},
  url           = {https://arxiv.org/abs/2612.15267}
}
```

## License

Apache-2.0, see [LICENSE](LICENSE).
