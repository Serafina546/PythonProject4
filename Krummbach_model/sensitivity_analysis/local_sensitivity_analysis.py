"""
Local (one-at-a-time, OAT) sensitivity analysis of the hydrological model chain.

Every calibrated parameter is perturbed around the calibrated optimum (best_params.json)
while all other parameters stay fixed. For each perturbation the model chain is re-run
(warm-up -> evaluation period) and four target variables are computed:

    - KGE                  overall dynamics (peaks / volume)
    - Log-NSE              low flow / baseflow
    - Bias (%)             water balance (sum(Q_sim - Q_obs) / sum(Q_obs))
    - Icemelt (mm/year)    mean annual glacier ice melt, catchment average

The sensitivity measure is the least-squares slope of each target versus the relative
parameter step (including the base run), scaled to a +REPORT_STEP change of the parameter.
-> "How much does the target change if the parameter is increased by 10 %?"

The script re-uses the model chain, objective functions, data and parameter bounds of the
calibration script, so both always stay consistent.

Expected folder layout (project root):
    main_model.py
    best_params.json
    model_functions/
    parameter_calibration/parameter_calibration.py
    sensitivity_analysis/sensitivity_analysis.py      <- this file
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

### Configuration

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent                            # project root (contains model_functions/)
CALIB_DIR = ROOT_DIR / "parameter_calibration"
CALIB_FILE = CALIB_DIR / "parameter_calibration.py"
PARAMS_FILE = ROOT_DIR / "best_params.json"

EVAL_PERIOD = "calibration"   # "calibration" (1983-2009) or "validation" (2010-2020)

# "relative": step = fraction of |parameter value|  (elasticity-like, good for log-scale params such as k)
# "range"   : step = fraction of (upper bound - lower bound)  (same absolute scale logic for all params)
PERTURB_MODE = "relative"
STEPS = [-0.10, -0.05, 0.05, 0.10]   # perturbation steps (fractions of the reference above)
REPORT_STEP = 0.10                   # sensitivities are reported as "change of target per +10 % step"

TARGETS = {
    "KGE": "KGE (-)",
    "LogNSE": "Log-NSE (-)",
    "Bias": "Water balance bias (%)",
    "Icemelt": "Ice melt (mm/year)",
}
STEP_TEXT = "of parameter value" if PERTURB_MODE == "relative" else "of parameter range"

os.chdir(CALIB_DIR)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_spec = importlib.util.spec_from_file_location("parameter_calibration", CALIB_FILE)
cal = importlib.util.module_from_spec(_spec)
sys.modules["parameter_calibration"] = cal
_spec.loader.exec_module(cal)



### Helper functions

def load_best_params():
    # Load calibrated parameters in the order expected by run_model.
    with open(PARAMS_FILE) as f:
        bp = json.load(f)
    missing = [n for n in cal.PARAM_NAMES if n not in bp]
    if missing:
        raise KeyError(f"best_params.json is missing parameters: {missing}. "
                       "Please run the current calibration first.")
    return np.array([bp[n] for n in cal.PARAM_NAMES], dtype=float)


def evaluate(params):
    # Run warm-up + evaluation period for one parameter set and return the four targets.
    nan_result = {key: np.nan for key in TARGETS}

    # warm-up -> calibration period (final states are needed for the validation start)
    Q_sim, states, comp = cal.simulate_periods(params, return_components=True)
    df = cal.calib_data

    if EVAL_PERIOD == "validation":
        Q_sim, _, comp = cal.run_model(params, cal.val_data, initial_states=states,
                                       return_components=True)
        df = cal.val_data

    if not np.all(np.isfinite(Q_sim)):
        return nan_result

    Q_obs = df["discharge_spec(mm/d)"].to_numpy(dtype=float)
    return {
        "KGE": cal.compute_kge(Q_obs, Q_sim),
        "LogNSE": cal.compute_log_nse(Q_obs, Q_sim),
        "Bias": cal.compute_bias(Q_obs, Q_sim),
        "Icemelt": float(np.mean(comp["Icemelt"]) * 365.25),   # mm/d -> mm/year
    }


def step_reference(value, lo, hi):
    # Reference size that the relative step is multiplied with.
    full_range = hi - lo
    if PERTURB_MODE == "range":
        return full_range
    # relative mode: fall back to the range if the value is (almost) zero,
    # otherwise the perturbation would be zero and carry no information
    return abs(value) if abs(value) > 0.01 * full_range else full_range


def local_slope(steps, values, base_value):
    # Least-squares slope of target vs. relative step, including the base run at step 0.
    x = np.concatenate([[0.0], steps])
    y = np.concatenate([[base_value], values])
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return np.nan
    return np.polyfit(x[ok], y[ok], 1)[0]



### OAT runs

def run_oat(p0):
    # Perturb each parameter one at a time and collect all runs in a long-format table.
    base = evaluate(p0)
    refs, records = {}, []

    for j, name in enumerate(cal.PARAM_NAMES):
        lo, hi = cal.bounds[j]
        ref = step_reference(p0[j], lo, hi)
        refs[name] = ref
        print(f"[{j + 1:2d}/{len(cal.PARAM_NAMES)}] {name}")

        for step in STEPS:
            p = p0.copy()
            p[j] = np.clip(p0[j] + step * ref, lo, hi)   # stay inside the calibration bounds
            actual_step = (p[j] - p0[j]) / ref
            if actual_step == 0.0:                       # parameter sits on the bound in this direction
                continue
            records.append({
                "parameter": name,
                "step": step,
                "actual_step": actual_step,
                "clipped": abs(actual_step - step) > 1e-12,
                "value": p[j],
                **evaluate(p),
            })

    return base, refs, pd.DataFrame(records)


def summarize(p0, base, refs, runs):
    # One row per parameter: change of each target per +REPORT_STEP parameter change.
    rows = []
    for j, name in enumerate(cal.PARAM_NAMES):
        lo, hi = cal.bounds[j]
        sub = runs[runs["parameter"] == name]
        row = {
            "value": p0[j],
            "at_bound": min(p0[j] - lo, hi - p0[j]) < 0.02 * (hi - lo),   # same flag as in the calibration
            "clipped": bool(sub["clipped"].any()) if len(sub) else True,
            "n_runs": len(sub),
        }
        for key in TARGETS:
            slope = local_slope(sub["actual_step"].to_numpy(), sub[key].to_numpy(), base[key])
            row[f"sens_{key}"] = slope * REPORT_STEP
        rows.append(pd.Series(row, name=name))
    return pd.DataFrame(rows)



### Plots

def plot_tornado(summary):
    # One horizontal bar chart per target, parameters sorted by absolute effect.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (key, label) in zip(axes.ravel(), TARGETS.items()):
        s = summary[f"sens_{key}"].dropna()
        s = s.reindex(s.abs().sort_values().index)            # largest effect at the top
        colors = ["tab:blue" if v >= 0 else "tab:red" for v in s.values]
        ax.barh(s.index, s.values, color=colors, alpha=0.85)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel(f"Change per +{REPORT_STEP:.0%} {STEP_TEXT}", fontsize=9)
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    fig.suptitle(f"Local sensitivity (OAT) around the optimum – period: {EVAL_PERIOD}", fontsize=13)
    fig.tight_layout()
    return fig


def plot_heatmap(summary):
    # Parameters x targets; colour = sensitivity normalised per target, text = absolute change.
    cols = [f"sens_{key}" for key in TARGETS]
    mat = summary[cols].to_numpy(dtype=float)

    col_max = np.nanmax(np.abs(mat), axis=0)
    col_max[~np.isfinite(col_max) | (col_max == 0)] = 1.0     # avoid division by zero for flat targets
    norm = mat / col_max

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(norm, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(list(TARGETS.values()), rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(summary.index, fontsize=9)
    for i in range(mat.shape[0]):
        for k in range(mat.shape[1]):
            if np.isfinite(mat[i, k]):
                ax.text(k, i, f"{mat[i, k]:.2g}", ha="center", va="center", fontsize=8,
                        color="white" if abs(norm[i, k]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="normalised per target (max. |effect| = 1)")
    ax.set_title(f"Sensitivity per +{REPORT_STEP:.0%} {STEP_TEXT}", fontsize=11)
    fig.tight_layout()
    return fig



### Main

if __name__ == "__main__":
    p0 = load_best_params()

    print(f"Period: {EVAL_PERIOD} | Mode: {PERTURB_MODE} | Steps: {STEPS}\n")
    base, refs, runs = run_oat(p0)

    # sanity check: should reproduce the numbers printed by the calibration script
    print("\nBase run (optimised parameters):")
    for key, label in TARGETS.items():
        print(f"  {label:24s}: {base[key]:.3f}")

    summary = summarize(p0, base, refs, runs)

    print(f"\nChange of each target per +{REPORT_STEP:.0%} {STEP_TEXT}:")
    print(summary.to_string(float_format=lambda v: f"{v:.4g}"))

    print("\nRanking (top 5 by |effect|):")
    for key, label in TARGETS.items():
        top = summary[f"sens_{key}"].dropna().abs().sort_values(ascending=False).head(5).index
        entries = ", ".join(f"{n} ({summary.loc[n, f'sens_{key}']:+.3g})" for n in top)
        print(f"  {label:24s}: {entries}")

    if summary["at_bound"].any():
        print("\nNote: parameters at the edge of their calibration range (sensitivity may be one-sided only): "
              + ", ".join(summary.index[summary["at_bound"]]))


    fig1 = plot_tornado(summary)
    fig2 = plot_heatmap(summary)
    plt.show()