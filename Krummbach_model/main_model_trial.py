import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from PET_model_function import calculate_hargreaves_pet
from interception_model_function import run_interception_model
from flowerpot_quick_runoff_model_function import run_flowerpot_model
from groundwater_model_function import run_groundwater_model
from elevation_bands_function import run_elevation_bands, check_bands
from water_balance_function import print_water_balance   # ÄNDERUNG (Variante B)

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

P = pd.Series(P).fillna(0.0).to_numpy()

### Parameter
# ÄNDERUNG: Parameter werden aus der Kalibrierung geladen (best_params.json),
# damit Modell und Kalibrierung immer dieselben Werte verwenden.
with open("best_params.json") as f:
    bp = json.load(f)
print("Geladene Parameter:")
for name, val in bp.items():
    print(f"  {name:16s}: {val:.4f}")

# Feste (nicht kalibrierte) Parameter
DDF_ICE = 7.0

# Höhenbänder: (untere Grenze, obere Grenze, Fläche km², Gletscherfläche km²)
BAND_LIMITS = [
    (1800, 2200, 12.0, 0.0),
    (2200, 2600, 5.0, 0.0),
    (2600, 3000, 2.0, 0.5),
]
BANDS = [{"z": (z_min + z_max) / 2, "area": area, "glacier_area": g_area}
         for z_min, z_max, area, g_area in BAND_LIMITS]

Z_REF = check_bands(BANDS)   # flächengewichtete mittlere Höhe = Referenzhöhe

## 1. Calculate PET
PET = calculate_hargreaves_pet(
    dates=dates,
    T_mean=T_mean,
    T_min=T_min,
    T_max=T_max,
    latitude_deg=46.230046)

## 2. interception model
P_net, Evap_icept, PET_transpiration, Unloading = run_interception_model(
    P=P,
    PET=PET,
    icept_threshold=bp["icept_threshold"])

## 3. snow model and glacial melt per elevation band
# ÄNDERUNG (Variante B): sfcf (Schneekorrekturfaktor) wird mitgegeben
snow_params = dict(T_snow=bp["T_snow"], T_rain=bp["T_rain"], m_f=bp["m_f"],
                   T_T=0.0, sfcf=bp.get("sfcf", 1.0))

eb = run_elevation_bands(
    P=P,
    P_net=P_net,
    T=T_mean,
    bands=BANDS,
    z_ref=Z_REF,
    snow_params=snow_params,
    ddf_ice=DDF_ICE,
    lapse=-0.0065,
    p_grad=bp["p_grad"],
    initial_states=None)
Outflow = eb["Outflow"]
Icemelt_catchment = eb["Icemelt_catchment"]

## 4. Flowerpot model (soil/storage model)
Q_fast, Q_interflow, Percolation, S_soil, ET_soil = run_flowerpot_model(
    P_eff=Outflow,
    PET_remaining=PET_transpiration,
    k=bp["k"],
    perc_max=bp["perc_max"],
    S_max=bp["s_max"],
    beta=bp["beta"],
    S0=0.0)

## 5. Groundwater model (Gesättigte Zone / Grundwasser)
Q_baseflow, S_gw, GW_loss = run_groundwater_model(
    Percolation=Percolation,
    k_gw=bp["k_gw"],
    alpha=1.0,
    loss_fraction=0.0,
    S_gw0=100.0)

## 6. Gesamtabfluss (Summe aus allen Abflusskomponenten)
Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment

## 7. Wasserbilanz (ganze Zeitreihe)
# ÄNDERUNG (Variante B): mit korrigiertem Niederschlag und simulierter Verdunstung
print_water_balance(
    P=P,
    Q_obs=Q_obs,
    Q_sim=Q_modelled,
    PET=PET,
    ET_sim=Evap_icept + ET_soil,
    Icemelt=Icemelt_catchment,
    Snow_extra=eb["Snow_extra"],
    label="ganze Zeitreihe")


### Plots
# 0. Abflusskomponenten (mittlerer Jahresgang)
comp = pd.DataFrame({
    "Q_obs": Q_obs,
    "Q_modelled": Q_modelled,
    "Q_fast": Q_fast,
    "Q_interflow": Q_interflow,
    "Q_baseflow": Q_baseflow,
    "Icemelt": Icemelt_catchment,
    "Schnee-Outflow": Outflow,
}, index=dates)

# nur Tage mit gültigem Q_obs, damit Q_obs und Simulation denselben Zeitraum abdecken
monthly = comp[comp["Q_obs"].notna()].groupby(comp.index[comp["Q_obs"].notna()].month).mean()
print(monthly.round(2))

ax = monthly[["Q_fast", "Q_interflow", "Q_baseflow", "Icemelt"]].plot(
    kind="bar", stacked=True, figsize=(10, 4), alpha=0.7)
ax.plot(range(12), monthly["Q_obs"], color="black", marker="o", label="Q_obs")
ax.set_xticklabels(range(1, 13), rotation=0)
ax.set_xlabel("Monat")
ax.set_ylabel("mm/d")
ax.legend()
plt.tight_layout()
plt.show()

# 1. Hydrologisches Jahr definieren und Tag des Jahres berechnen
data['hydro_year'] = data.index.map(lambda x: int(x.year + 1) if x.month >= 10 else int(x.year))


def get_hydro_day(row):
    h_year = int(row['hydro_year'])
    start_date = pd.Timestamp(year=h_year - 1, month=10, day=1)
    return (row.name - start_date).days + 1


data['hydro_day'] = data.apply(get_hydro_day, axis=1)

data['Q_modelled'] = Q_modelled
data['Q_obs'] = Q_obs

# 2. Schleife über jedes einzelne hydrologische Jahr
for hydro_year, group in data.groupby('hydro_year'):
    # Nur Jahre mit nahezu vollständigen Daten plotten (mind. 350 Tage)
    if len(group) > 350
        plt.figure(figsize=(10, 4))
        plt.plot(group['hydro_day'], group['Q_obs'], label='Beobachtet ($Q_{obs}$)',
                 color='black', linewidth=1.5, alpha=0.8)
        plt.plot(group['hydro_day'], group['Q_modelled'], label='Modelliert ($Q_{modelled}$)',
                 color='red', linewidth=1.5)
        plt.xlabel("Tag des hydrologischen Jahres (1. Okt = Tag 1)", fontsize=10)
        plt.ylabel("Abfluss (mm/d)", fontsize=10)
        plt.title(f"Hydrologisches Jahr {hydro_year} (1. Okt {hydro_year - 1} – 30. Sep {hydro_year})",
                  fontsize=12)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.xlim(1, 366)
        plt.tight_layout()
        plt.show()