"""
Global sensitivity analysis (Morris screening) of the hydrological model chain.

In contrast to the local OAT analysis (which only looks at small steps around the optimum),
all parameters are varied over their FULL calibration bounds. The Morris method does this with
"trajectories": random start points in parameter space, then every parameter is changed once,
one after the other. Each change gives one "elementary effect" (change of a target).

Two numbers are computed per parameter and target:

    mu*    mean of the absolute elementary effects -> importance of the parameter.
           Unit = unit of the target, and it is approximately the change of the target when the
           parameter moves across its full range (so parameters are directly comparable).
    sigma  standard deviation of the elementary effects -> non-linearity / interactions.
           sigma / mu* > 0.5 means that the effect depends on the values of the other parameters
           (or is non-linear).

Targets (same as in the local analysis, calibration period):

    - KGE                  overall dynamics (peaks / volume)
    - Log-NSE              low flow / baseflow
    - Bias (%)             water balance (sum(Q_sim - Q_obs) / sum(Q_obs))
    - Icemelt (mm/year)    mean annual glacier ice melt, catchment average

The script re-uses the model chain, objective functions, data and parameter bounds of the
calibration script, so all analyses stay consistent.

Requires: pip install SALib

Expected folder layout (project root):
    main_model.py
    best_params.json
    model_functions/
    parameter_calibration/parameter_calibration.py
    sensitivity_analysis/global_sensitivity_analysis.py      <- this file
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from SALib.analyze import morris as morris_analyze
from SALib.sample import morris as morris_sample

### Configuration

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent                            # project root (contains model_functions/)
CALIB_DIR = ROOT_DIR / "parameter_calibration"
CALIB_FILE = CALIB_DIR / "parameter_calibration.py"

N_TRAJECTORIES = 40       # number of Morris trajectories -> N * (n_parameters + 1) model runs
NUM_LEVELS = 4            # number of grid levels per parameter
SEED = 42
METRIC_FLOOR = -1.0       # KGE / Log-NSE below this value are set to it (bad parameter sets would dominate mu*)
SIGMA_RATIO = 0.5         # sigma / mu* above this value -> non-linear / interacting parameter

TARGETS = {
    "KGE": "KGE (-)",
    "LogNSE": "Log-NSE (-)",
    "Bias": "Water balance bias (%)",
    "Icemelt": "Ice melt (mm/year)",
}

os.chdir(CALIB_DIR)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_spec = importlib.util.spec_from_file_location("parameter_calibration", CALIB_FILE)
cal = importlib.util.module_from_spec(_spec)
sys.modules["parameter_calibration"] = cal
_spec.loader.exec_module(cal)


### Model evaluation

def evaluate(params):
    # Run warm-up + calibration period for one parameter set and return the four targets.
    Q_sim, _, comp = cal.simulate_periods(params, return_components=True)
    if not np.all(np.isfinite(Q_sim)):
        return {key: np.nan for key in TARGETS}

    Q_obs = cal.calib_data["discharge_spec(mm/d)"].to_numpy(dtype=float)
    return {
        "KGE": cal.compute_kge(Q_obs, Q_sim),
        "LogNSE": cal.compute_log_nse(Q_obs, Q_sim),
        "Bias": cal.compute_bias(Q_obs, Q_sim),
        "Icemelt": float(np.mean(comp["Icemelt"]) * 365.25),   # mm/d -> mm/year
    }


def run_samples(X):
    # Evaluate every parameter set of the Morris sample (order must not change).
    Y = {key: np.empty(len(X)) for key in TARGETS}
    t0 = time.time()
    for i, x in enumerate(X):
        result = evaluate(x)
        for key in TARGETS:
            Y[key][i] = result[key]
        if (i + 1) % 50 == 0 or i + 1 == len(X):
            print(f"  {i + 1}/{len(X)} runs  ({(time.time() - t0) / 60:.1f} min)")
    return Y


def clean_outputs(Y):
    # Failed runs and extremely bad fits must not dominate the elementary effects.
    for key in TARGETS:
        bad = ~np.isfinite(Y[key])
        if bad.any():
            print(f"  {key}: {bad.sum()} failed runs replaced")
        Y[key][bad] = METRIC_FLOOR if key in ("KGE", "LogNSE") else np.nanmean(Y[key])
    for key in ("KGE", "LogNSE"):
        Y[key] = np.maximum(Y[key], METRIC_FLOOR)
        print(f"  {key}: {np.mean(Y[key] <= METRIC_FLOOR):.0%} of the runs at the floor ({METRIC_FLOOR})")
    return Y


### Morris analysis

def analyse(problem, X, y):
    # Morris indices of one target as a table (one row per parameter).
    res = morris_analyze.analyze(problem, X, y, num_levels=NUM_LEVELS, seed=SEED)
    df = pd.DataFrame({"mu_star": res["mu_star"],
                       "mu_star_conf": res["mu_star_conf"],     # 95 % confidence interval of mu*
                       "sigma": res["sigma"]}, index=res["names"])
    df["sigma/mu_star"] = df["sigma"] / df["mu_star"].replace(0, np.nan)
    return df


### Plots

def plot_mu_star(results):
    # Importance of the parameters (mu*), one bar chart per target.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (key, label) in zip(axes.ravel(), TARGETS.items()):
        df = results[key].sort_values("mu_star")              # largest effect at the top
        ax.barh(df.index, df["mu_star"], xerr=df["mu_star_conf"], color="tab:blue",
                alpha=0.85, capsize=2)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("μ* (mean absolute change over the full parameter range)", fontsize=9)
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    fig.suptitle("Global sensitivity (Morris screening) – importance of the parameters", fontsize=13)
    fig.tight_layout()
    return fig


def plot_mu_sigma(results):
    # mu* vs. sigma: points above the dashed line = non-linear or interacting parameters.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (key, label) in zip(axes.ravel(), TARGETS.items()):
        df = results[key]
        ax.scatter(df["mu_star"], df["sigma"], color="tab:blue")
        for name in df["mu_star"].nlargest(6).index:         # label only the most important ones
            ax.annotate(name, (df.loc[name, "mu_star"], df.loc[name, "sigma"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=8)
        x_max = df["mu_star"].max() * 1.05
        ax.plot([0, x_max], [0, SIGMA_RATIO * x_max], color="black", linestyle="--",
                linewidth=0.8, label=f"σ = {SIGMA_RATIO} · μ*")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("μ* (importance)", fontsize=9)
        ax.set_ylabel("σ (non-linearity / interactions)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle("Global sensitivity (Morris screening) – non-linearity and interactions", fontsize=13)
    fig.tight_layout()
    return fig


### Main

if __name__ == "__main__":
    problem = {"num_vars": len(cal.PARAM_NAMES),
               "names": cal.PARAM_NAMES,
               "bounds": [list(b) for b in cal.bounds]}      # full calibration bounds

    X = morris_sample.sample(problem, N_TRAJECTORIES, num_levels=NUM_LEVELS, seed=SEED)
    print(f"Morris screening: {N_TRAJECTORIES} trajectories x {problem['num_vars'] + 1} "
          f"= {len(X)} model runs\n")

    Y = run_samples(X)
    print("\nChecking model outputs:")
    Y = clean_outputs(Y)

    results = {key: analyse(problem, X, Y[key]) for key in TARGETS}

    for key, label in TARGETS.items():
        print(f"\n{label}  (sorted by mu*)")
        print(results[key].sort_values("mu_star", ascending=False).to_string(
            float_format=lambda v: f"{v:.4g}"))

    # compact overview: mu* of every target relative to its most important parameter
    overview = pd.DataFrame({key: results[key]["mu_star"] / results[key]["mu_star"].max()
                             for key in TARGETS})
    print("\nNormalised mu* (1 = most important parameter of this target):")
    print(overview.to_string(float_format=lambda v: f"{v:.2f}"))

    fig1 = plot_mu_star(results)
    fig2 = plot_mu_sigma(results)
    plt.show()