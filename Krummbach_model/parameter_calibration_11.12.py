
'''
worked well yesterday
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.optimize import differential_evolution

from PET_model_function import calculate_hargreaves_pet
from interception_model_function import run_interception_model
from flowerpot_quick_runoff_model_function import run_flowerpot_model
from groundwater_model_function import run_groundwater_model_2   # ÄNDERUNG: 2 Grundwasserspeicher
from elevation_bands_function import run_elevation_bands, check_bands
from water_balance_function import print_water_balance

plt.rcParams["font.family"] = "Arial"

# read and merge data
data_sim = pd.read_csv(r"../data/CAMELS_CH_sim_based_2244.csv", parse_dates=["date"])
data_obs = pd.read_csv(r"../data/CAMELS_CH_obs_based_2244.csv", parse_dates=["date"])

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
DDF_ICE = 7.0

# ÄNDERUNG: Startwert für den langsamen Grundwasserspeicher.
# Er wird so gesetzt, dass er am Anfang ungefähr den typischen Winterabfluss liefert
# (Q = k_slow * S  ->  S = Q / k_slow). So ist der Speicher nach dem Warm-up nahe am
# Gleichgewicht, auch wenn k_slow sehr klein ist (lange Verweilzeit).
Q_WINTER_INIT = 0.7   # mm/d, ungefährer Winterabfluss aus Q_obs (Jan/Feb)

# Höhenbänder: (untere Grenze, obere Grenze, Fläche km², Gletscherfläche km²)
BAND_LIMITS = [
    (1800, 2200, 12.0, 0.0),
    (2200, 2600, 5.0, 0.0),
    (2600, 3000, 2.0, 0.1249), # glacier area taken from camels data
]
BANDS = [{"z": (z_min + z_max) / 2, "area": area, "glacier_area": g_area}
         for z_min, z_max, area, g_area in BAND_LIMITS]

Z_REF = check_bands(BANDS)   # flächengewichtete mittlere Höhe = Referenzhöhe
p
def compute_log_nse(q_obs, q_sim):
    mask = ~np.isnan(q_obs) & ~np.isnan(q_sim) & (q_obs > 0) & (q_sim > 0)
    q_obs, q_sim = np.log(q_obs[mask]), np.log(q_sim[mask])
    return 1 - np.sum((q_obs - q_sim) ** 2) / np.sum((q_obs - np.mean(q_obs)) ** 2)


def compute_bias(q_obs, q_sim):
    mask = ~np.isnan(q_obs) & ~np.isnan(q_sim)
    q_obs, q_sim = q_obs[mask], q_sim[mask]
    return np.sum(q_sim - q_obs) / np.sum(q_obs) * 100  # in Prozent


def compute_kge(q_obs, q_sim):
    # NEU (für später): Kling-Gupta-Efficiency, 1 = perfekt
    mask = ~np.isnan(q_obs) & ~np.isnan(q_sim)
    o, s_ = q_obs[mask], q_sim[mask]
    r = np.corrcoef(o, s_)[0, 1]
    alpha = np.std(s_) / np.std(o)
    beta_ = np.mean(s_) / np.mean(o)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta_ - 1) ** 2)


### 3. Modellkette für einen Zeitraum
def run_model(params, df, initial_states=None, return_components=False):

    # 1. Parameter entpacken
    # ÄNDERUNG: k_gw = schneller GW-Speicher, + k_gw_slow und frac_slow für den langsamen
    (T_snow, T_rain, m_f, icept_threshold, k, k_gw, perc_max,
     p_grad, beta, s_max, sfcf, k_gw_slow, frac_slow) = params

    # 2. Anfangszustände (ÄNDERUNG: zwei Grundwasserspeicher)
    if initial_states is None:
        initial_states = {"bands": None, "S": 0.0,
                          "S_gw_fast": 0.0,
                          "S_gw_slow": Q_WINTER_INIT / k_gw_slow}

    # Inputs immer aus df nehmen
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
    snow_params = dict(T_snow=T_snow, T_rain=T_rain, m_f=m_f, T_T=0.0, sfcf=sfcf)

    eb = run_elevation_bands(
        P=P_df,
        P_net=P_net,
        T=T_df,
        bands=BANDS,
        z_ref=Z_REF,
        snow_params=snow_params,
        ddf_ice=DDF_ICE,
        lapse=-0.0065,
        p_grad=p_grad,
        initial_states=initial_states["bands"],
    )
    Outflow = eb["Outflow"]
    Icemelt_catchment = eb["Icemelt_catchment"]

    # 7. Flowerpot
    Q_fast, Q_interflow, Percolation, S, ET_soil = run_flowerpot_model(
        P_eff=Outflow,
        PET_remaining=PET_transpiration,
        k=k,
        perc_max=perc_max,
        S_max=s_max,
        beta=beta,
        S0=initial_states["S"],
    )

    # 8. Grundwasser (ÄNDERUNG: zwei parallele Speicher)
    Q_baseflow, Q_gw_fast, Q_gw_slow, S_gw_fast, S_gw_slow = run_groundwater_model_2(
        Percolation=Percolation,
        k_fast=k_gw,
        k_slow=k_gw_slow,
        frac_slow=frac_slow,
        S_fast0=initial_states["S_gw_fast"],
        S_slow0=initial_states["S_gw_slow"],
    )

    # 9. Gesamtabfluss
    Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment

    # 10. Endzustände
    final_states = {
        "bands": eb["final_states"],
        "S": S[-1],
        "S_gw_fast": S_gw_fast[-1],
        "S_gw_slow": S_gw_slow[-1],
    }

    if return_components:
        components = dict(Q_fast=Q_fast, Q_interflow=Q_interflow,
                          Q_gw_fast=Q_gw_fast, Q_gw_slow=Q_gw_slow,
                          Q_baseflow=Q_baseflow, Icemelt=Icemelt_catchment,
                          Outflow=Outflow,
                          ET=Evap_icept + ET_soil,
                          Snow_extra=eb["Snow_extra"],
                          SWE=eb["SWE"], SWE_bands=eb["SWE_bands"],
                          S=S, S_gw_fast=S_gw_fast, S_gw_slow=S_gw_slow)
        return Q_modelled, final_states, components
    return Q_modelled, final_states


### 4. Kalibrierung
def simulate_periods(params, return_components=False):
    # Warm-up wird mit jedem Parametersatz neu gerechnet; Endzustände = Start der Kalibrierung
    _, states_warm = run_model(params, warmup_data)
    return run_model(params, calib_data, initial_states=states_warm,
                     return_components=return_components)


def objective_function(params, metric="nse"):
    Q_sim, _ = simulate_periods(params)
    Q_obs_cal = calib_data["discharge_spec(mm/d)"].values
    if not np.all(np.isfinite(Q_sim)):
        return 1e6
    if metric == "nse":
        return 1 - compute_nse(Q_obs_cal, Q_sim)
    if metric == "log_nse":
        return 1 - compute_log_nse(Q_obs_cal, Q_sim)
    if metric == "kge":
        return 1 - compute_kge(Q_obs_cal, Q_sim)
    if metric == "bias":
        return abs(compute_bias(Q_obs_cal, Q_sim))
    raise ValueError(f"Unbekannte Zielfunktion: {metric}")


# Reihenfolge der Parameter (muss mit run_model übereinstimmen)
PARAM_NAMES = ["T_snow", "T_rain", "m_f", "icept_threshold", "k", "k_gw", "perc_max",
               "p_grad", "beta", "s_max", "sfcf", "k_gw_slow", "frac_slow"]
bounds = [
    (-1.0, 2.0),    # T_snow    ÄNDERUNG: erweitert
    (1.0, 4.0),     # T_rain    ÄNDERUNG: erweitert
    (1.0, 6.0),     # m_f
    (0.0, 3.0),     # icept_threshold  ÄNDERUNG: erweitert
    (0.001, 0.5),   # k         Interflow
    (0.02, 0.3),    # k_gw      ÄNDERUNG: jetzt SCHNELLER GW-Speicher (ca. 3-50 Tage)
    (0.5, 20.0),    # perc_max  ÄNDERUNG: erweitert
    (0.0, 0.0015),  # p_grad    Niederschlagszunahme pro m Höhe (0 - 15 % pro 100 m)
    (1.0, 4.0),     # beta      Nichtlinearität der Abflussbildung
    (50.0, 500.0),  # s_max     ÄNDERUNG: erweitert (alte Kalibrierung lag bei 394)
    (1.0, 1.5),     # sfcf      Schneekorrekturfaktor
    (0.001, 0.03),  # k_gw_slow NEU: LANGSAMER GW-Speicher (ca. 33-1000 Tage)
    (0.0, 1.0),     # frac_slow NEU: Anteil der Perkolation in den langsamen Speicher
]

if __name__ == "__main__":
    result = differential_evolution(
        objective_function, bounds,
        args=("nse",),          # "nse", "log_nse", "kge" oder "bias"
        seed=42,
        maxiter=50,
        popsize=15,
        # ÄNDERUNG: nutzt alle Prozessorkerne -> deutlich schneller.
        # Falls es Probleme gibt, diese Zeile auskommentieren.
        workers=-1, updating="deferred",
    )
    print(result.success)
    print(result.message)

    best_params = result.x
    print("Best parameters:")
    for name, val in zip(PARAM_NAMES, best_params):
        lo, hi = bounds[PARAM_NAMES.index(name)]
        flag = "  <- am Rand!" if min(val - lo, hi - val) < 0.02 * (hi - lo) else ""
        print(f"  {name:16s}: {val:.4f}{flag}")
    print(f"  Verweilzeit GW schnell : {1 / best_params[PARAM_NAMES.index('k_gw')]:.0f} Tage")
    print(f"  Verweilzeit GW langsam : {1 / best_params[PARAM_NAMES.index('k_gw_slow')]:.0f} Tage")

    # Bestwerte speichern, damit das Modellskript sie laden kann
    with open("best_params.json", "w") as f:
        json.dump(dict(zip(PARAM_NAMES, best_params.tolist())), f, indent=2)

    ### 5. Validierung und Auswertung
    Q_calib_sim, states_calib, comp_cal = simulate_periods(best_params, return_components=True)
    Q_calib_obs = calib_data["discharge_spec(mm/d)"].values

    print(f"Calibration NSE: {compute_nse(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration Log-NSE: {compute_log_nse(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration KGE: {compute_kge(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration Bias: {compute_bias(Q_calib_obs, Q_calib_sim):.2f}%")

    # Validierung: Anfangszustände = Endzustände der Kalibrierung
    Q_val_sim, _ = run_model(best_params, val_data, initial_states=states_calib)
    Q_val_obs = val_data["discharge_spec(mm/d)"].values

    print(f"Validation NSE: {compute_nse(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation Log-NSE: {compute_log_nse(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation KGE: {compute_kge(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation Bias: {compute_bias(Q_val_obs, Q_val_sim):.2f}%")

    ## 6. Wasserbilanz (Kalibrierungsperiode 1983-2009)
    calib_mask = (dates >= "1983-01-01") & (dates <= "2009-12-31")
    print_water_balance(
        P=calib_data["precipitation(mm/d)"].values,
        Q_obs=Q_calib_obs,
        Q_sim=Q_calib_sim,
        PET=PET[calib_mask],
        ET_sim=comp_cal["ET"],
        Icemelt=comp_cal["Icemelt"],
        Snow_extra=comp_cal["Snow_extra"],
        label="Kalibrierung 1983-2009")

    # Kontrolle: wächst der Schnee in einem Band über die Jahre an?
    print("\nSWE pro Band am Ende der Kalibrierung (mm):",
          np.round(comp_cal["SWE_bands"][:, -1], 0))
    # Kontrolle: Füllstand der Grundwasserspeicher (Anfang vs. Ende der Kalibrierung)
    print(f"GW schnell  Anfang/Ende (mm): {comp_cal['S_gw_fast'][0]:.0f} / {comp_cal['S_gw_fast'][-1]:.0f}")
    print(f"GW langsam  Anfang/Ende (mm): {comp_cal['S_gw_slow'][0]:.0f} / {comp_cal['S_gw_slow'][-1]:.0f}")

'''


import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.optimize import differential_evolution

from PET_model_function import calculate_hargreaves_pet
from interception_model_function import run_interception_model
from flowerpot_quick_runoff_model_function import run_flowerpot_model
from groundwater_model_function import run_groundwater_model_2   # ÄNDERUNG: 2 Grundwasserspeicher
from elevation_bands_function import run_elevation_bands, check_bands
from water_balance_function import print_water_balance

plt.rcParams["font.family"] = "Arial"

# read and merge data
data_sim = pd.read_csv(r"../data/CAMELS_CH_sim_based_2244.csv", parse_dates=["date"])
data_obs = pd.read_csv(r"../data/CAMELS_CH_obs_based_2244.csv", parse_dates=["date"])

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
DDF_ICE = 7.0

# ÄNDERUNG: Startwert für den langsamen Grundwasserspeicher.
# Er wird so gesetzt, dass er am Anfang ungefähr den typischen Winterabfluss liefert
# (Q = k_slow * S  ->  S = Q / k_slow). So ist der Speicher nach dem Warm-up nahe am
# Gleichgewicht, auch wenn k_slow sehr klein ist (lange Verweilzeit).
Q_WINTER_INIT = 0.7   # mm/d, ungefährer Winterabfluss aus Q_obs (Jan/Feb)

# Höhenbänder: (untere Grenze, obere Grenze, Fläche km², Gletscherfläche km²)
# Flächen geschätzt, so dass Summe = 19 km² und mittlere Höhe ≈ 2271 m (CAMELS-CH)
BAND_LIMITS = [
    (1800, 2200, 9.0, 0.0),
    (2200, 2600, 7.0, 0.0),
    (2600, 3000, 3.0, 0.1249),
]
BANDS = [{"z": (z_min + z_max) / 2, "area": area, "glacier_area": g_area}
         for z_min, z_max, area, g_area in BAND_LIMITS]

Z_REF = 2271.0                    # mittlere Höhe laut CAMELS-CH
check_bands(BANDS, z_ref=Z_REF)   # warnt, falls die Bänder nicht dazu passen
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


def compute_kge(q_obs, q_sim):
    # NEU (für später): Kling-Gupta-Efficiency, 1 = perfekt
    mask = ~np.isnan(q_obs) & ~np.isnan(q_sim)
    o, s_ = q_obs[mask], q_sim[mask]
    r = np.corrcoef(o, s_)[0, 1]
    alpha = np.std(s_) / np.std(o)
    beta_ = np.mean(s_) / np.mean(o)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta_ - 1) ** 2)


### 3. Modellkette für einen Zeitraum
def run_model(params, df, initial_states=None, return_components=False):

    # 1. Parameter entpacken
    # ÄNDERUNG: k_gw = schneller GW-Speicher, + k_gw_slow und frac_slow für den langsamen
    (T_snow, T_rain, m_f, icept_threshold, k, k_gw, perc_max,
     p_grad, beta, s_max, sfcf, k_gw_slow, frac_slow, m_f_amp) = params

    # 2. Anfangszustände (ÄNDERUNG: zwei Grundwasserspeicher)
    if initial_states is None:
        initial_states = {"bands": None, "S": 0.0,
                          "S_gw_fast": 0.0,
                          "S_gw_slow": Q_WINTER_INIT / k_gw_slow}

    # Inputs immer aus df nehmen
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
    # ÄNDERUNG: nur Regen wird interzeptiert, Schneefall fällt durch in die Schneedecke
    P_net, Evap_icept, PET_transpiration, Unloading = run_interception_model(
        P=P_df,
        PET=PET_df,
        icept_threshold=icept_threshold,
        T=T_df, T_snow=T_snow, T_rain=T_rain,
    )

    # 5.+6. Schnee und Gletscher pro Höhenband
    # ÄNDERUNG: saisonaler Schmelzfaktor (m_f_amp, Tag des Jahres doy)
    snow_params = dict(T_snow=T_snow, T_rain=T_rain, m_f=m_f, T_T=0.0, sfcf=sfcf,
                       m_f_amp=m_f_amp, doy=df.index.day_of_year.values)

    eb = run_elevation_bands(
        P=P_df,
        P_net=P_net,
        T=T_df,
        bands=BANDS,
        z_ref=Z_REF,
        snow_params=snow_params,
        ddf_ice=DDF_ICE,
        lapse=-0.0065,
        p_grad=p_grad,
        initial_states=initial_states["bands"],
    )
    Outflow = eb["Outflow"]
    Icemelt_catchment = eb["Icemelt_catchment"]

    # 7. Flowerpot
    Q_fast, Q_interflow, Percolation, S, ET_soil = run_flowerpot_model(
        P_eff=Outflow,
        PET_remaining=PET_transpiration,
        k=k,
        perc_max=perc_max,
        S_max=s_max,
        beta=beta,
        S0=initial_states["S"],
    )

    # 8. Grundwasser (ÄNDERUNG: zwei parallele Speicher)
    Q_baseflow, Q_gw_fast, Q_gw_slow, S_gw_fast, S_gw_slow = run_groundwater_model_2(
        Percolation=Percolation,
        k_fast=k_gw,
        k_slow=k_gw_slow,
        frac_slow=frac_slow,
        S_fast0=initial_states["S_gw_fast"],
        S_slow0=initial_states["S_gw_slow"],
    )

    # 9. Gesamtabfluss
    Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment

    # 10. Endzustände
    final_states = {
        "bands": eb["final_states"],
        "S": S[-1],
        "S_gw_fast": S_gw_fast[-1],
        "S_gw_slow": S_gw_slow[-1],
    }

    if return_components:
        components = dict(Q_fast=Q_fast, Q_interflow=Q_interflow,
                          Q_gw_fast=Q_gw_fast, Q_gw_slow=Q_gw_slow,
                          Q_baseflow=Q_baseflow, Icemelt=Icemelt_catchment,
                          Outflow=Outflow,
                          ET=Evap_icept + ET_soil,
                          Snow_extra=eb["Snow_extra"],
                          SWE=eb["SWE"], SWE_bands=eb["SWE_bands"],
                          S=S, S_gw_fast=S_gw_fast, S_gw_slow=S_gw_slow)
        return Q_modelled, final_states, components
    return Q_modelled, final_states


### 4. Kalibrierung
def simulate_periods(params, return_components=False):
    # Warm-up wird mit jedem Parametersatz neu gerechnet; Endzustände = Start der Kalibrierung
    _, states_warm = run_model(params, warmup_data)
    return run_model(params, calib_data, initial_states=states_warm,
                     return_components=return_components)


def objective_function(params, metric="nse"):
    Q_sim, _ = simulate_periods(params)
    Q_obs_cal = calib_data["discharge_spec(mm/d)"].values
    if not np.all(np.isfinite(Q_sim)):
        return 1e6
    if metric == "nse":
        return 1 - compute_nse(Q_obs_cal, Q_sim)
    if metric == "log_nse":
        return 1 - compute_log_nse(Q_obs_cal, Q_sim)
    if metric == "kge":
        return 1 - compute_kge(Q_obs_cal, Q_sim)
    if metric == "bias":
        return abs(compute_bias(Q_obs_cal, Q_sim))
    if metric == "kge_log":
        # NEU: Hoch- und Niedrigwasser gleich gewichtet (KGE + Log-NSE)
        return 1 - (0.5 * compute_kge(Q_obs_cal, Q_sim)
                    + 0.5 * compute_log_nse(Q_obs_cal, Q_sim))
    raise ValueError(f"Unbekannte Zielfunktion: {metric}")


# Reihenfolge der Parameter (muss mit run_model übereinstimmen)
PARAM_NAMES = ["T_snow", "T_rain", "m_f", "icept_threshold", "k", "k_gw", "perc_max",
               "p_grad", "beta", "s_max", "sfcf", "k_gw_slow", "frac_slow", "m_f_amp"]
bounds = [
    (-1.0, 2.0),    # T_snow    ÄNDERUNG: erweitert
    (1.0, 4.0),     # T_rain    ÄNDERUNG: erweitert
    (1.0, 6.0),     # m_f
    (0.0, 2.0),     # icept_threshold  ÄNDERUNG: max. 2 mm (physikalisch plausibel)
    (0.001, 0.5),   # k         Interflow
    (0.02, 0.3),    # k_gw      ÄNDERUNG: jetzt SCHNELLER GW-Speicher (ca. 3-50 Tage)
    (0.5, 20.0),    # perc_max  ÄNDERUNG: erweitert
    (0.0, 0.0015),  # p_grad    Niederschlagszunahme pro m Höhe (0 - 15 % pro 100 m)
    (1.0, 4.0),     # beta      Nichtlinearität der Abflussbildung
    (50.0, 500.0),  # s_max     ÄNDERUNG: erweitert (alte Kalibrierung lag bei 394)
    (1.0, 1.5),     # sfcf      Schneekorrekturfaktor
    (0.001, 0.01),  # k_gw_slow ÄNDERUNG: wirklich LANGSAMER GW-Speicher (ca. 100-1000 Tage)
    (0.0, 1.0),     # frac_slow Anteil der Perkolation in den langsamen Speicher
    (0.0, 3.0),     # m_f_amp   NEU: Amplitude saisonaler Schmelzfaktor (Juni hoch, Dez. tief)
]

if __name__ == "__main__":
    result = differential_evolution(
        objective_function, bounds,
        args=("kge_log",),      # ÄNDERUNG: "nse", "log_nse", "kge", "kge_log" oder "bias"
        seed=42,
        maxiter=200,
        popsize=15,
        # ÄNDERUNG: nutzt alle Prozessorkerne -> deutlich schneller.
        # Falls es Probleme gibt, diese Zeile auskommentieren.
        workers=-1, updating="deferred",
    )
    print(result.success)
    print(result.message)

    best_params = result.x
    print("Best parameters:")
    for name, val in zip(PARAM_NAMES, best_params):
        lo, hi = bounds[PARAM_NAMES.index(name)]
        flag = "  <- am Rand!" if min(val - lo, hi - val) < 0.02 * (hi - lo) else ""
        print(f"  {name:16s}: {val:.4f}{flag}")
    print(f"  Verweilzeit GW schnell : {1 / best_params[PARAM_NAMES.index('k_gw')]:.0f} Tage")
    print(f"  Verweilzeit GW langsam : {1 / best_params[PARAM_NAMES.index('k_gw_slow')]:.0f} Tage")

    # Bestwerte speichern, damit das Modellskript sie laden kann
    with open("best_params.json", "w") as f:
        json.dump(dict(zip(PARAM_NAMES, best_params.tolist())), f, indent=2)

    ### 5. Validierung und Auswertung
    Q_calib_sim, states_calib, comp_cal = simulate_periods(best_params, return_components=True)
    Q_calib_obs = calib_data["discharge_spec(mm/d)"].values

    print(f"Calibration NSE: {compute_nse(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration Log-NSE: {compute_log_nse(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration KGE: {compute_kge(Q_calib_obs, Q_calib_sim):.3f}")
    print(f"Calibration Bias: {compute_bias(Q_calib_obs, Q_calib_sim):.2f}%")

    # Validierung: Anfangszustände = Endzustände der Kalibrierung
    Q_val_sim, _, comp_val = run_model(best_params, val_data, initial_states=states_calib,
                                       return_components=True)
    Q_val_obs = val_data["discharge_spec(mm/d)"].values

    print(f"Validation NSE: {compute_nse(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation Log-NSE: {compute_log_nse(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation KGE: {compute_kge(Q_val_obs, Q_val_sim):.3f}")
    print(f"Validation Bias: {compute_bias(Q_val_obs, Q_val_sim):.2f}%")

    ## 6. Wasserbilanz (Kalibrierungsperiode 1983-2009)
    calib_mask = dates.isin(calib_data.index)
    print_water_balance(
        P=calib_data["precipitation(mm/d)"].values,
        Q_obs=Q_calib_obs,
        Q_sim=Q_calib_sim,
        PET=PET[calib_mask],
        ET_sim=comp_cal["ET"],
        Icemelt=comp_cal["Icemelt"],
        Snow_extra=comp_cal["Snow_extra"],
        label="Kalibrierung 1983-2009")

    print(f"\nEisschmelze Kalibrierung: {comp_cal['Icemelt'].mean() * 365.25:.0f} mm/Jahr")
    print(f"Eisschmelze Validierung : {comp_val['Icemelt'].mean() * 365.25:.0f} mm/Jahr")
    m_f_best = best_params[PARAM_NAMES.index('m_f')]
    amp_best = best_params[PARAM_NAMES.index('m_f_amp')]
    print(f"Schmelzfaktor Juni / Dezember: {m_f_best + amp_best:.2f} / {max(0, m_f_best - amp_best):.2f}")

    # Kontrolle: wächst der Schnee in einem Band über die Jahre an?
    print("\nSWE pro Band am Ende der Kalibrierung (mm):",
          np.round(comp_cal["SWE_bands"][:, -1], 0))
    # Kontrolle: Füllstand der Grundwasserspeicher (Anfang vs. Ende der Kalibrierung)
    print(f"GW schnell  Anfang/Ende (mm): {comp_cal['S_gw_fast'][0]:.0f} / {comp_cal['S_gw_fast'][-1]:.0f}")
    print(f"GW langsam  Anfang/Ende (mm): {comp_cal['S_gw_slow'][0]:.0f} / {comp_cal['S_gw_slow'][-1]:.0f}")