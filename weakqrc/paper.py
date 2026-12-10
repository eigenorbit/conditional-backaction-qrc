"""Shared definitions for the paper notebook: the figure style, the readouts compared and their colours, the
choice of settings on the validation rows, the classical references and small plotting helpers.

The notebook starts with ``from weakqrc.paper import *``, which also brings in numpy (np), matplotlib.pyplot (plt)
and the modules campaign (C), reservoir (aq), tasks (bm) and spreading (ps)."""
import os
import shutil

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

from weakqrc import campaign as C     # every experiment, cached in results/*.json
from weakqrc import reservoir as aq   # noqa: F401  reservoirs, weak readouts, device noise
from weakqrc import tasks as bm       # the four tasks and the readout
from weakqrc import spreading as ps   # noqa: F401  channel descriptors

PI = np.pi
THETAS, SEEDS = C.THETAS, C.SEEDS
TASKS = bm.TASKS   # three benchmarks + a real-world physical series
METRIC = {"stm": "cap", "narma": "r2", "santafe": "r2mean", "respiration": "r2"}   # all higher-is-better
SHORT = {"stm": "STM", "narma": "NARMA-10", "santafe": "Santa Fe", "respiration": "Respiration"}
YLAB = {"stm": "Memory capacity", "narma": r"$R^2$", "santafe": r"$R^2$ forecast", "respiration": r"$R^2$ forecast"}

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Readout colours: sky blue (phase damping), green (amplitude damping), indigo (tilted reset), grey (random flip)
# and amber (unconditioned rotation).  Every pair stays apart under protan / deutan / tritan colour blindness
# (OKLab distance >= 8).
C_PD, C_AD, C_TILT, C_FLIP, C_UNCOND = "#29b6ff", "#1fa37a", "#4c5feb", "#6f6a82", "#e8a86b"
# (name, colour, line style, marker) for every arm; colours follow the arm in every figure.
ARMS = {
    ("dephasing", None):         ("Phase damping", C_PD, "-", "o"),
    ("amplitude_damping", None): ("Amplitude damping", C_AD, "-", "s"),
    ("reset_y", PI / 2):         ("Tilted reset", C_TILT, "-", "D"),
    ("reset_mix", PI / 2):       ("Random flip (control)", C_FLIP, "--", "X"),
}
TILTED = ("reset_y", "reset_mix")

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 105, "font.size": 9.5, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "lines.linewidth": 1.6, "lines.markersize": 5.5, "lines.markeredgecolor": SURFACE,
    "lines.markeredgewidth": 0.8, "legend.frameon": False, "legend.fontsize": 8.5, "text.color": INK})
# Paper figures: larger type and lines, for printing at about half the size (with plt.rc_context(PAPER): ...).
PAPER = {"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 14.5, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
         "legend.fontsize": 14, "lines.linewidth": 2.6, "lines.markersize": 8, "lines.markeredgewidth": 1.2,
         "axes.linewidth": 1.0, "grid.linewidth": 0.8, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
         "xtick.major.size": 5, "ytick.major.size": 5, "axes.titlepad": 10}
# Larger type, for the main-text figures (Figs. 2 and 3 of the paper).
LARGE = {**PAPER, "axes.titlesize": 17, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
         "legend.fontsize": 15.5}


def M(task):
    """Experiment holding the single-qubit readout map for this task."""
    return "readouts_respiration" if task == "respiration" else "readouts"


def where(arm, **kw):
    """The filter of ``C.table`` for readout ``arm`` = (back_action, phi), plus the settings ``kw``."""
    w = dict(back_action=arm[0], **kw)
    if arm[0] in TILTED:
        w["phi"] = arm[1]
    return w


def key(task, Ns, val=False):
    """Result key.  Validation keys rank settings, so they use the unfloored R^2 (= mean squared
    error ranking): the Santa Fe validation rows fall on a quiet stretch of the laser, where even
    good models have a negative R^2."""
    if val:
        return f"{task}|{Ns}|" + {"r2": "r2raw", "r2mean": "r2meanraw"}.get(METRIC[task], METRIC[task]) + "|val"
    return f"{task}|{Ns}|{METRIC[task]}"


def pick(name, task, Ns, w, over=("theta",)):
    """Choose the settings `over` on the validation rows (mean over instances);
    return the test mean, test std and the chosen settings."""
    V = C.table(name, key(task, Ns, True), over, w)
    T = C.table(name, key(task, Ns), over, w)
    g = max(V, key=lambda q: V[q][0])
    return T[g][0], T[g][1], dict(zip(over, g))


ESN = C.esn_table()


def as_metric(task, r2):
    """Per-target R^2 -> the reported number (memory capacity for STM, first-target R^2 otherwise)."""
    r2 = np.asarray(r2)
    if METRIC[task] == "cap":
        return float(np.clip(r2, 0, None).sum())
    if METRIC[task] == "r2mean":
        return float(np.clip(r2, 0, None).mean())
    return float(max(0.0, r2[0]))


def esn(task, N):
    """The reported score of the classical ESN with ``N`` nodes on ``task``."""
    return as_metric(task, ESN[f"{task}|N{N}"]["r2"])


def _delay(task, m):
    """Linear readout of the current and m past inputs: the trivial memory baseline."""
    s, Y = bm.load_task(task)
    return as_metric(task, bm.readout_r2(bm.delay_line_features(s, m), Y))


DELAY = {t: _delay(t, 4) for t in TASKS}          # the five most recent inputs


def yaxis(ax, task, log=False):
    """Label the metric axis (every metric is an R^2-type score: higher is better)."""
    ax.set_ylabel(YLAB[task])
    if METRIC[task] == "r2":
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(lo, -0.02), min(hi, 1.02))


def line(ax, x, m, s, style, label=None, ls=None, sem=True):
    """Mean over the instances, with error bars of one standard error (s is the s.d. over the instances, or already
    the standard error when sem=False)."""
    name, col, ls0, mk = style
    s = s / np.sqrt(len(SEEDS)) if sem else s
    ax.plot(x, m, ls=ls or ls0, marker=mk, color=col, label=label or name,
            mfc=SURFACE if (ls or ls0) != "-" else col, mec=col, mew=1.1)
    errbar(ax, x, m, s, col)


def errbar(ax, x, m, s, col):
    """Error bars of one standard error, behind the markers and cut at zero (every score here is >= 0)."""
    m, s = np.asarray(m, float), np.asarray(s, float)
    ax.errorbar(x, m, yerr=[np.minimum(s, np.maximum(m, 0)), s], fmt="none", ecolor=col, elinewidth=1.4,
                capsize=4, capthick=1.4, zorder=1.9)


def save(fig, name):
    """Save a figure in figures/ and, when the manuscript folder is present, copy it byte for byte to
    manuscript/figures/, which the manuscript includes."""
    fig.savefig(os.path.join("figures", name), bbox_inches="tight")
    if os.path.isdir(os.path.join("manuscript", "figures")):
        shutil.copyfile(os.path.join("figures", name), os.path.join("manuscript", "figures", name))


def theta_axis(ax):
    """Label an x axis of read strengths theta = pi/8 ... pi."""
    ax.set_xticks([PI / 8, PI / 4, PI / 2, 3 * PI / 4, PI], [r"$\pi/8$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.set_xlabel(r"Measurement strength $\theta$")


def legend_below(fig, ax, ncol=3, pad=0.10, handles=None):
    """One legend below the figure, each label once (``handles``: (handles, labels), default those of ``ax``)."""
    h, l = handles or ax.get_legend_handles_labels()
    seen, H, L = set(), [], []
    for hh, ll in zip(h, l):
        if ll not in seen:
            seen.add(ll)
            H.append(hh)
            L.append(ll)
    fig.legend(H, L, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, pad, 1, 1))


def row(label, vals, fmt="{:7.3f}", width=46):
    """Print a labelled row of numbers."""
    print(f"  {label:{width}s}" + " ".join(fmt.format(v) for v in vals))


def shots_label(Ns):
    """'exact' for ``Ns=None``, else the shot budget as '1e4', '1e5', ..."""
    return "exact" if Ns is None else f"1e{int(np.log10(Ns))}"


# The readouts compared throughout.  Gates conditioned on the click: damping (X) and tilted reset (R_y(phi)).
# Two controls: the conditioned flip without coherence, and the same gate after every read, click or not
# (not conditioned: a fixed unitary, i.e. a different reservoir read with the plain readout).
ARMS[("reset_y", None)] = ("Tilted reset", C_TILT, "-", "D")                       # phi chosen on validation
ARMS[("always_y", None)] = ("Unconditioned rotation (control)", C_UNCOND, "-.", "v")
CTRL = {"plain": (("dephasing", None), M, dict(back_action="dephasing"), [None]),
        "fixed": (("always_y", None), lambda t: "fixed_gate", dict(back_action="always_y"), C.PHIS + [PI]),
        "flip": (("reset_mix", PI / 2), M, dict(back_action="reset_mix"), [PI / 2]),
        "damping": (("amplitude_damping", None), M, dict(back_action="amplitude_damping"), [None]),
        "tilt": (("reset_y", None), M, dict(back_action="reset_y"), C.PHIS)}
MAIN = [CTRL[k] for k in ("plain", "fixed", "damping", "tilt")]
MAIN3 = [("dephasing", None), ("amplitude_damping", None), ("reset_y", PI / 2)]
TAUS = [1.0, 3.0, 10.0, 30.0, 100.0]
BUD = [10 ** 4, 10 ** 5, 10 ** 6, None]


def pick_phi(name, task, Ns, w, phis, over=("theta", "tau")):
    """Choose phi (when the readout has one) and the settings `over` on the validation rows.
    Returns (test mean, test s.e.m., chosen phi, chosen settings)."""
    best = None
    for f in phis:
        ww = dict(w) if f is None else dict(w, phi=f)
        V = C.table(name, key(task, Ns, True), over, ww)
        T = C.table(name, key(task, Ns), over, ww)
        for g in V:
            if best is None or V[g][0] > best[0]:
                best = (V[g][0], T[g][0], T[g][1] / np.sqrt(T[g][2]), f, dict(zip(over, g)))
    return best[1:]


def arm_vs_tau(arm, task, Ns):
    """``pick_phi`` of readout ``arm`` (an entry of CTRL) at every evolution time of TAUS (theta chosen at each)."""
    _, src_, w, phis = arm
    return [pick_phi(src_(task), task, Ns, dict(w, tau=tau), phis, ("theta",)) for tau in TAUS]


def arm_vs_shots(arm, task):
    """``pick_phi`` of readout ``arm`` (an entry of CTRL) at every shot budget of BUD (theta and tau chosen at each)."""
    _, src_, w, phis = arm
    return [pick_phi(src_(task), task, Ns, w, phis) for Ns in BUD]


def tau_axis(a):
    """Label a logarithmic x axis of evolution times tau."""
    a.set_xscale("log")
    a.set_xticks(TAUS, [f"{x:g}" for x in TAUS])
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xlabel(r"Evolution time $\tau$")


def shots_axis(a):
    """Label an x axis of the shot budgets of BUD."""
    a.set_xticks(range(len(BUD)), [r"$10^4$", r"$10^5$", r"$10^6$", "exact"])
    a.set_xlabel("Shots")


def fmt_row(label, r, show_phi):
    """A labelled row of ``pick_phi`` results, with the chosen phi in brackets if ``show_phi``."""
    cells = (f"{x[0]:6.3f}" + (f" ({x[2] / PI:.2f}pi)" if show_phi and x[2] is not None else "") for x in r)
    return f"  {label:46s}" + " ".join(cells)


def classical_lines(a, t):
    """The classical references of task ``t``: the 6-node ESN and the 5-tap delay line."""
    a.axhline(esn(t, 6), color=MUTED, ls="--", lw=1.8, label="Classical ESN, 6 nodes")
    a.axhline(DELAY[t], color=INK, ls=(0, (1, 3)), lw=1.8, label="Linear delay line, 5 taps")
