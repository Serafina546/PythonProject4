import numpy as np
import pandas as pd
from SALib.analyze import morris as morris_analyze
from SALib.sample import morris as morris_sample

from snow_model_function import run_snow_model
from PET_model_function import calculate_hargreaves_pet
from interception_model_function import run_interception_model
from flowerpot_quick_runoff_model_function import run_flowerpot_model
from groundwater_model_function import run_groundwater_model
from Glacial_melt_function import glacier_melt
from elevation_bands_function import run_elevation_bands, check_bands


# 1. Daten einlesen und vorbereiten
data_sim = pd.read_csv(r"../data/CAMELS_CH_sim_based_2244.csv", parse_dates=["date"])
data_obs = pd.read_csv(r"../data/CAMELS_CH_obs_based_2244.csv", parse_dates=["date"])

data_obs = data_obs.set_index("date")
data_sim = data_sim.set_index("date")
data = data_obs.join(data_sim, how="inner", suffixes=("_obs", "_sim"))

dates = data.index
P = pd.Series(data["precipitation(mm/d)"].values).fillna(0.0).to_numpy(dtype=float)
T_mean = data["temperature_mean(degC)"].to_numpy(dtype=float)
T_min = data["temperature_min(degC)"].to_numpy(dtype=float)
T_max = data["temperature_max(degC)"].to_numpy(dtype=float)
Q_obs = data["discharge_spec(mm/d)"].to_numpy(dtype=float)

LATITUDE_DEG = 46.230046
DDF_ICE = 7.0

# Höhenbänder: (untere Grenze, obere Grenze, Fläche km², Gletscherfläche km²)
BAND_LIMITS = [
    (1800, 2200, 12.0, 0.0),
    (2200, 2600, 5.0, 0.0),
    (2600, 3000, 2.0, 0.5),
]
BANDS = [
    {"z": (z_min + z_max) / 2.0, "area": area, "glacier_area": g_area}
    for z_min, z_max, area, g_area in BAND_LIMITS
]
Z_REF = check_bands(BANDS)

# PET hängt hier nur von Datum, Temperatur und Breitengrad ab -> vorab berechnen spart Zeit
PET = calculate_hargreaves_pet(
    dates=dates,
    T_mean=T_mean,
    T_min=T_min,
    T_max=T_max,
    latitude_deg=LATITUDE_DEG,
)

VALID_MASK = np.isfinite(Q_obs)


def kling_gupta_efficiency(q_sim: np.ndarray, q_obs: np.ndarray, mask: np.ndarray) -> float:
    sim = q_sim[mask]
    obs = q_obs[mask]
    if len(sim) < 2 or np.std(sim) == 0 or np.std(obs) == 0 or np.mean(obs) == 0:
        return np.nan
    r = np.corrcoef(sim, obs)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


# 2. Sensitivitätsproblem (Parameter + Wertebereiche) definieren
# Passen Sie die Grenzen bei Bedarf an Ihre physikalischen Annahmen an.
problem = {
    "num_vars": 11,
    "names": [
        "icept_threshold",
        "T_snow",
        "T_rain",
        "m_f",
        "lapse",
        "p_grad",
        "k",
        "perc_max",
        "S_max",
        "beta",
        "k_gw",
    ],
    "bounds": [
        [0.0, 5.0],          # icept_threshold (mm)
        [-2.0, 3.0],         # T_snow (°C)
        [0.5, 6.0],          # T_rain (°C)
        [1.0, 10.0],         # m_f (mm/°C/d)
        [-0.010, -0.002],    # lapse (°C/m)
        [-0.001, 0.002],     # p_grad (1/m)
        [0.01, 0.9],         # k (1/d)
        [0.5, 30.0],         # perc_max (mm/d)
        [50.0, 800.0],       # S_max (mm)
        [0.5, 5.0],          # beta (-)
        [0.001, 0.5],        # k_gw (1/d)
    ],
}


# 3. Modellkette als Funktion kapseln
def run_hydro_model(params: np.ndarray) -> dict:
    (
        icept_threshold,
        T_snow,
        T_rain,
        m_f,
        lapse,
        p_grad,
        k,
        perc_max,
        S_max,
        beta,
        k_gw,
    ) = params

    # Sicherstellen, dass T_rain nicht unter T_snow fällt
    if T_rain < T_snow:
        T_rain = T_snow + 0.1

    P_net, Evap_icept, PET_transpiration, Unloading = run_interception_model(
        P=P,
        PET=PET,
        icept_threshold=float(icept_threshold),
    )

    snow_params = {
        "T_snow": float(T_snow),
        "T_rain": float(T_rain),
        "m_f": float(m_f),
        "T_T": 0.0,
    }

    eb = run_elevation_bands(
        P=P,
        P_net=P_net,
        T=T_mean,
        bands=BANDS,
        z_ref=Z_REF,
        snow_params=snow_params,
        ddf_ice=DDF_ICE,
        lapse=float(lapse),
        p_grad=float(p_grad),
        initial_states=None,
    )
    Outflow = eb["Outflow"]
    Icemelt_catchment = eb["Icemelt_catchment"]

    Q_fast, Q_interflow, Percolation, S_soil, ET_soil = run_flowerpot_model(
        P_eff=Outflow,
        PET_remaining=PET_transpiration,
        k=float(k),
        perc_max=float(perc_max),
        S_max=float(S_max),
        beta=float(beta),
        S0=0.0,
    )

    Q_baseflow, S_gw, GW_loss = run_groundwater_model(
        Percolation=Percolation,
        k_gw=float(k_gw),
        alpha=1.0,
        loss_fraction=0.0,
        S_gw0=100.0,
    )

    Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment

    return {
        "q_sim": Q_modelled,
        "mean_q": float(np.nanmean(Q_modelled[VALID_MASK])),
        "mean_icemelt": float(np.nanmean(Icemelt_catchment[VALID_MASK])),
        "kge": kling_gupta_efficiency(Q_modelled, Q_obs, VALID_MASK),
    }


# 4. Stichproben erzeugen und Modell ausführen (Morris Screening)
# num_trajectories = 20 bei 11 Parametern -> 20 * (11 + 1) = 240 Modellläufe
param_values = morris_sample.sample(problem, N=20, num_levels=4, optimal_trajectories=None)

y_mean_q = np.zeros(len(param_values))
y_mean_icemelt = np.zeros(len(param_values))
y_kge = np.zeros(len(param_values))

for i, x in enumerate(param_values):
    try:
        res = run_hydro_model(x)
        y_mean_q[i] = res["mean_q"]
        y_mean_icemelt[i] = res["mean_icemelt"]
        y_kge[i] = res["kge"]
    except Exception as exc:
        print(f"Warnung bei Lauf {i}: {exc}")
        y_mean_q[i] = np.nan
        y_mean_icemelt[i] = np.nan
        y_kge[i] = np.nan


# 5. Sensitivitäten analysieren und sortiert ausgeben
def analyze_and_print(y: np.ndarray, title: str):
    valid_runs = np.isfinite(y)
    if not np.all(valid_runs):
        print(f"\nHinweis ({title}): {(~valid_runs).sum()} Läufe mit NaN/Fehler.")
    si = morris_analyze.analyze(
        problem,
        param_values,
        y,
        conf_level=0.95,
        print_to_console=False,
        num_levels=4,
    )
    df_si = pd.DataFrame(
        {
            "Parameter": si["names"],
            "mu_star (Einfluss)": si["mu_star"],
            "sigma (Wechselwirkung/Nichtlin.)": si["sigma"],
            "mu (Richtung)": si["mu"],
        }
    ).sort_values("mu_star (Einfluss)", ascending=False)

    print(f"\n=== Sensitivitätsranking: {title} ===")
    print(df_si.to_string(index=False))


analyze_and_print(y_mean_q, "Mittlerer Abfluss Q_modelled (mm/d)")
analyze_and_print(y_kge, "Modellgüte KGE (-)")
analyze_and_print(y_mean_icemelt, "Mittlere Gletscherschmelze Icemelt (mm/d)")