import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.optimize import differential_evolution
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model_functions.snow_model_function import run_snow_model
from model_functions.PET_model_function import calculate_hargreaves_pet
from model_functions.interception_model_function import run_interception_model
from model_functions.flowerpot_quick_runoff_model_function import run_flowerpot_model
from model_functions.Glacial_melt_function import glacier_melt
from model_functions.groundwater_model_function import run_groundwater_model
from model_functions.elevation_bands_function import run_elevation_bands, check_bands

plt.rcParams["font.family"] = "Arial"

# read and merge data
data_sim = pd.read_csv(r"../../../data/CAMELS_CH_sim_based_2244.csv", parse_dates=["date"])
data_obs = pd.read_csv(r"../../../data/CAMELS_CH_obs_based_2244.csv", parse_dates=["date"])

data_obs = data_obs.set_index("date")
data_sim = data_sim.set_index("date")
data = data_obs.join(data_sim, how="inner", suffixes=("_obs", "_sim"))

# extract variables
dates = data.index
P = data["precipitation(mm/d)"].values
T_mean = data["temperature_mean(degC)"].to_numpy(dtype=float)
T_min = data["temperature_min(degC)"].to_numpy(dtype=float)
T_max = data["temperature_max(degC)"].to_numpy(dtype=float)
Q_obs = data["discharge_spec(mm/d)"].to_numpy(dtype=float)

# Fehlende Niederschlagswerte = 0
s = pd.Series(P)
print(f"Anzahl fehlender Niederschlagswerte: {s.isna().sum()}")
P = s.fillna(0.0).to_numpy()

# run_model liest den Niederschlag aus dem DataFrame, daher dort auch NaN -> 0 setzen
data["precipitation(mm/d)"] = P

# PET für das ganze Gebiet (wird für die Wasserbilanz am Schluss gebraucht)
PET = calculate_hargreaves_pet(
    dates=dates,
    T_mean=T_mean,
    T_min=T_min,
    T_max=T_max,
    latitude_deg=46.230046)

# Feste (nicht kalibrierte) Parameter
# ÄNDERUNG: S_MAX und BETA sind jetzt kalibriert (siehe bounds), p_grad ebenfalls
DDF_ICE = 7.0

# Höhenbänder: (untere Grenze, obere Grenze, Fläche km², Gletscherfläche km²)
# ÄNDERUNG: hierher verschoben (ausserhalb von run_model), damit run_model sie kennt.
# Summe der Flächen = Einzugsgebiet (hier 19 km²), Summe Gletscherfläche = 0.5 km²
BAND_LIMITS = [
    (1800, 2200, 12.0, 0.0),
    (2200, 2600, 5.0, 0.0),
    (2600, 3000, 2.0, 0.5),
]
BANDS = [{"z": (z_min + z_max) / 2, "area": area, "glacier_area": g_area}
         for z_min, z_max, area, g_area in BAND_LIMITS]

Z_REF = check_bands(BANDS)   # flächengewichtete mittlere Höhe = Referenzhöhe
print("Bänder:", BANDS)
print(f"Referenzhöhe: {Z_REF:.0f} m")

### 1. Zeitraum-Filter definieren
warmup_data = data.loc["1981-01-01":"1982-12-31"]  # Start mit leeren Speichern -> nicht auswerten
calib_data = data.loc["1983-01-01":"2009-12-31"]
val_data = data.loc["2010-01-01":"2020-12-31"]


### 2. Objective functions
def compute_nse(q_obs, q_sim):
    mask = ~np.isnan(q_obs) & ~np.isnan(q_sim)
    q_obs, q_sim = q_obs[mask], q_sim[mask]
    return 1 - np.sum((q_obs - q_sim) ** 2) / np.sum((q_obs - np.mean(q_obs)) ** 2)


def compute_log_nse(q_obs, q_sim):
    mask = ~np.isnan(q_obs) & ~np.isnan(q_sim) & (q_obs > 0) & (q_sim > 0)
    q_obs, q_sim = np.log(q_obs[mask]), np.log(q_sim[mask])
    return 1 - np.sum((q_obs - q_sim) ** 2) / np.sum((q_obs - np.mean(q_obs)) ** 2)


def compute_bias(q_obs, q_sim):
    mask = ~np.isnan(q_obs) & ~np.isnan(q_sim)
    q_obs, q_sim = q_obs[mask], q_sim[mask]
    return np.sum(q_sim - q_obs) / np.sum(q_obs) * 100  # in Prozent


### 3. Modellkette für einen Zeitraum
def run_model(params, df, initial_states=None, return_components=False):

    # 1. Anfangszustände (ÄNDERUNG: auch Gletscherschnee und Grundwasser)
    # am Anfang von run_model:
    if initial_states is None:
        initial_states = {"bands": None, "S": 0.0, "S_gw": 100.0}

    # 2. Parameter entpacken
    # ÄNDERUNG: + p_grad, beta, s_max
    T_snow, T_rain, m_f, icept_threshold, k, k_gw, perc_max, p_grad, beta, s_max = params

    # Inputs IMMER aus df nehmen (ÄNDERUNG: nicht die globalen P / T_mean)
    P_df = df["precipitation(mm/d)"].values
    T_df = df["temperature_mean(degC)"].values

    # 3. PET
    PET_df = calculate_hargreaves_pet(
        dates=df.index,
        T_mean=T_df,
        T_min=df["temperature_min(degC)"].values,
        T_max=df["temperature_max(degC)"].values,
        latitude_deg=46.230046,
    )

    # 4. Interzeption
    P_net, Evap_icept, PET_transpiration, Unloading = run_interception_model(
        P=P_df,
        PET=PET_df,
        icept_threshold=icept_threshold,
    )

    # 5.+6. Schnee und Gletscher pro Höhenband
    snow_params = dict(T_snow=T_snow, T_rain=T_rain, m_f=m_f, T_T=0.0)

    eb = run_elevation_bands(
        P=P_df,
        P_net=P_net,
        T=T_df,
        bands=BANDS,
        z_ref=Z_REF,
        snow_params=snow_params,
        ddf_ice=DDF_ICE,
        lapse=-0.0065,
        p_grad=p_grad,          # ÄNDERUNG: kalibriert statt 0.0005
        initial_states=initial_states["bands"],
    )
    Outflow = eb["Outflow"]
    Icemelt_catchment = eb["Icemelt_catchment"]

    # 7. Flowerpot (ÄNDERUNG: 5 Rückgabewerte, inkl. Percolation)
    Q_fast, Q_interflow, Percolation, S, ET_soil = run_flowerpot_model(
        P_eff=Outflow,
        PET_remaining=PET_transpiration,
        k=k,
        perc_max=perc_max,      # ÄNDERUNG: kalibriert statt PERC_MAX
        S_max=s_max,            # ÄNDERUNG: kalibriert statt S_MAX
        beta=beta,              # ÄNDERUNG: kalibriert statt BETA
        S0=initial_states["S"],
    )

    # 8. Grundwasser (ÄNDERUNG: Anfangszustand wird weitergegeben)
    Q_baseflow, S_gw, GW_loss = run_groundwater_model(
        Percolation=Percolation,
        k_gw=k_gw,              # ÄNDERUNG: kalibriert statt K_GW
        alpha=1.0,
        loss_fraction=0.0,
        S_gw0=initial_states["S_gw"],
    )

    # 9. Gesamtabfluss (ÄNDERUNG: alle Komponenten + Eisschmelze)
    Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment

    # 10. Endzustände
    # am Ende von run_model:
    final_states = {
        "bands": eb["final_states"],
        "S": S[-1],
        "S_gw": S_gw[-1],
    }

    if return_components:
        components = dict(Q_fast=Q_fast, Q_interflow=Q_interflow,
                          Q_baseflow=Q_baseflow, Icemelt=Icemelt_catchment)
        return Q_modelled, final_states, components
    return Q_modelled, final_states


### 4. Kalibrierung
def simulate_periods(params):
    # Warm-up wird mit jedem Parametersatz neu gerechnet; Endzustände = Start der Kalibrierung
    Q_warm, states_warm = run_model(params, warmup_data)
    Q_calib, states_calib = run_model(params, calib_data, initial_states=states_warm)
    return Q_calib, states_calib


def objective_function(params, metric="nse"):
    Q_sim, _ = simulate_periods(params)
    Q_obs_cal = calib_data["discharge_spec(mm/d)"].values
    if not np.all(np.isfinite(Q_sim)):
        return 1e6
    if metric == "nse":
        return 1 - compute_nse(Q_obs_cal, Q_sim)
    if metric == "log_nse":
        return 1 - compute_log_nse(Q_obs_cal, Q_sim)
    if metric == "bias":
        return abs(compute_bias(Q_obs_cal, Q_sim))
    raise ValueError(f"Unbekannte Zielfunktion: {metric}")


# Reihenfolge: [T_snow, T_rain, m_f, icept_threshold, k, k_gw, perc_max, p_grad, beta, s_max]
PARAM_NAMES = ["T_snow", "T_rain", "m_f", "icept_threshold", "k", "k_gw", "perc_max",
               "p_grad", "beta", "s_max"]
bounds = [
    (0.0, 1.5),     # T_snow
    (1.5, 3.0),     # T_rain   (ÄNDERUNG: physikalisch übliche Werte)
    (1.0, 6.0),     # m_f
    (0.0, 2.0),     # icept_threshold
    (0.001, 0.5),   # k
    (0.01, 0.3),    # k_gw     (NEU)
    (0.5, 10.0),    # perc_max (NEU)
    (0.0, 0.0015),  # p_grad   (NEU) Niederschlagszunahme pro m Höhe (0 - 15 % pro 100 m)
    (1.0, 4.0),     # beta     (NEU) Nichtlinearität der Abflussbildung
    (10.0, 100.0),  # s_max    (NEU) maximaler Bodenspeicher [mm]
]

if __name__ == "__main__":
    result = differential_evolution(
        objective_function, bounds,
        args=("nse",),          # "nse", "log_nse" oder "bias"
        seed=42,
        maxiter=50,
        popsize=15,
        # workers=-1, updating="deferred",   # optional: schneller auf mehreren Kernen
    )
    print(result.success)
    print(result.message)

    best_params = result.x
    print("Best parameters:")
    for name, val in zip(PARAM_NAMES, best_params):
        lo, hi = bounds[PARAM_NAMES.index(name)]
        flag = "  <- am Rand!" if min(val - lo, hi - val) < 0.02 * (hi - lo) else ""
        print(f"  {name:16s}: {val:.4f}{flag}")

    # Bestwerte speichern, damit andere Skripte sie laden können
    import json
    with open("../../best_params.json", "w") as f:
        json.dump(dict(zip(PARAM_NAMES, best_params.tolist())), f, indent=2)

    ### 5. Validierung und Auswertung
    Q_calib_sim, states_calib = simulate_periods(best_params)
    Q_calib_obs = calib_data["discharge_spec(mm/d)"].values

    print(f"Calibration NSE: {compute_nse(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration Log-NSE: {compute_log_nse(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration Bias: {compute_bias(Q_calib_obs, Q_calib_sim):.2f}%")

    # Validierung: Anfangszustände = Endzustände der Kalibrierung
    Q_val_sim, _ = run_model(best_params, val_data, initial_states=states_calib)
    Q_val_obs = val_data["discharge_spec(mm/d)"].values

    print(f"Validation NSE: {compute_nse(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation Log-NSE: {compute_log_nse(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation Bias: {compute_bias(Q_val_obs, Q_val_sim):.2f}%")

    ## 6. Wasserbilanz prüfen (Kalibrierungsperiode 1983-2009)
    calib_mask = (dates >= "1983-01-01") & (dates <= "2009-12-31")

    # ÄNDERUNG: gemeinsame Maske, damit nur Tage mit gültigem Q_obs und Q_sim verglichen werden
    # (fehlende Q_obs-Tage verfälschten vorher P, Q_sim und PET gegenüber Q_obs)
    P_cal = calib_data["precipitation(mm/d)"].values
    Q_obs_cal = calib_data["discharge_spec(mm/d)"].values
    PET_cal = PET[calib_mask]

    valid = np.isfinite(Q_obs_cal) & np.isfinite(Q_calib_sim)
    n_days = valid.sum()
    n_years = n_days / 365.25

    print(f"Tage Kalibrierung gesamt : {len(Q_obs_cal)}")
    print(f"Fehlende Q_obs-Tage      : {np.isnan(Q_obs_cal).sum()}")
    print(f"Gültige Tage             : {n_days} ({n_years:.1f} Jahre)")

    P_sum = P_cal[valid].sum()
    Q_sum = Q_obs_cal[valid].sum()
    Q_sim_sum = Q_calib_sim[valid].sum()
    PET_sum = PET_cal[valid].sum()

    print("\nWasserbilanz (nur gültige Tage)")
    print(f"Σ P (Niederschlag)      : {P_sum:.0f} mm  ({P_sum / n_years:.0f} mm/Jahr)")
    print(f"Σ Q_obs (Abfluss beob.) : {Q_sum:.0f} mm  ({Q_sum / n_years:.0f} mm/Jahr)")
    print(f"Σ Q_sim (Abfluss sim.)  : {Q_sim_sum:.0f} mm  ({Q_sim_sum / n_years:.0f} mm/Jahr)")
    print(f"Σ PET                   : {PET_sum:.0f} mm  ({PET_sum / n_years:.0f} mm/Jahr)")
    print(f"Q_obs / P               : {Q_sum / P_sum:.2f}")
    print(f"Q_sim / P               : {Q_sim_sum / P_sum:.2f}")
    print(f"P - Q_obs (= reale Verdunstung, beob.): {P_sum - Q_sum:.0f} mm  ({(P_sum - Q_sum) / n_years:.0f} mm/Jahr)")
    print(f"P - Q_sim (= Verdunstung im Modell*)  : {P_sum - Q_sim_sum:.0f} mm  ({(P_sum - Q_sim_sum) / n_years:.0f} mm/Jahr)")
    print(f"(P - Q_obs) / PET       : {(P_sum - Q_sum) / PET_sum:.2f}")
    print("* Q_sim enthält Eisschmelze, die Differenz ist daher nur näherungsweise die Verdunstung.")

    # Für die Jahresplots: ganze Zeitreihe mit den besten Parametern
    Q_modelled_full, _ = run_model(best_params, data)