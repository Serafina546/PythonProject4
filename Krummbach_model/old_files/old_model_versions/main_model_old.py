import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model_functions.snow_model_function import run_snow_model
from model_functions.PET_model_function import calculate_hargreaves_pet
from model_functions.interception_model_function import run_interception_model
from model_functions.flowerpot_quick_runoff_model_function import run_flowerpot_model
from model_functions.groundwater_model_function import run_groundwater_model
from model_functions.Glacial_melt_function import glacier_melt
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

P = pd.Series(P).fillna(0.0).to_numpy()

### Model

# ÄNDERUNG: Feste (nicht kalibrierte) Parameter
DDF_ICE = 7.0

# ÄNDERUNG: Höhenbänder werden jetzt vor der Modellkette definiert, da sie im Schnee-/Gletschermodell gebraucht werden
# Höhenbänder: (untere Grenze, obere Grenze, Fläche km², Gletscherfläche km²)
# Summe der Flächen = Einzugsgebiet (hier 19 km²), Summe Gletscherfläche = 0.5 km²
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
# Input: Outflow (from snow model) and PET
# Output: Netto Precipitation (P_NET) and remaining PET for transpiration
# Parameter can be changed
P_net, Evap_icept, PET_transpiration, Unloading = run_interception_model(
    P=P,
    PET=PET,
    icept_threshold=0.0320)         # ÄNDERUNG: neue kalibrierte Parameter

## 3. snow model and glacial melt per elevation band
# ÄNDERUNG: Schnee- und Gletschermodell laufen jetzt pro Höhenband (ersetzt run_snow_model und glacier_melt)
# input: Precipitation (P), Net Precipitation (P_net) and Temperature (T_mean)
# Output: Outflow (Schnee) and Icemelt_catchment (Eisschmelze, auf das ganze Einzugsgebiet bezogen)
# Parameters can be changed
snow_params = dict(T_snow=1.4907, T_rain=2.9594, m_f=3.4909, T_T=0.0)

eb = run_elevation_bands(
    P=P,
    P_net=P_net,
    T=T_mean,
    bands=BANDS,
    z_ref=Z_REF,
    snow_params=snow_params,
    ddf_ice=DDF_ICE,
    lapse=-0.0065,
    p_grad=0.0,                     # ÄNDERUNG: kalibriert
    initial_states=None)
Outflow = eb["Outflow"]
Icemelt_catchment = eb["Icemelt_catchment"]

## 4. Flowerpot model (soil/storage model)
# Input: effective net precipitation and remaining PET
# Output: Output: Simulated discharge time series (Q), soil water storage (S), soil evaporation (ET_soil)
Q_fast, Q_interflow, Percolation, S_soil, ET_soil = run_flowerpot_model(
    P_eff=Outflow,
    PET_remaining=PET_transpiration,
    k=0.0953,                       # ÄNDERUNG: neue kalibrierte Parameter
    perc_max=9.9869,
    S_max=393.9192,                 # ÄNDERUNG: kalibriert statt 150.0
    beta=1.6568,                    # ÄNDERUNG: kalibriert statt 1.5
    S0=0.0)

## 5. Groundwater model (Gesättigte Zone / Grundwasser)
# Berechnet den langsamen Basisabfluss aus der Perkolation
Q_baseflow, S_gw, GW_loss = run_groundwater_model(
    Percolation=Percolation,
    k_gw=0.0587,                    # ÄNDERUNG: neue kalibrierte Parameter
    alpha=1.0,
    loss_fraction=0.0,
    S_gw0=100.0)

## 6. Gesamtabfluss (Summe aus allen Abflusskomponenten)
Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment


## 7. Wasserbilanz prüfen (ganze Zeitreihe)
# Gemeinsame Maske: nur Tage mit gültigem Q_obs und Q_modelled, damit P, Q und PET denselben Zeitraum abdecken
valid = np.isfinite(Q_obs) & np.isfinite(Q_modelled)
n_days = valid.sum()
n_years = n_days / 365.25

print(f"Tage gesamt              : {len(Q_obs)}")
print(f"Fehlende Q_obs-Tage      : {np.isnan(Q_obs).sum()}")
print(f"Gültige Tage             : {n_days} ({n_years:.1f} Jahre)")

P_sum = P[valid].sum()
Q_sum = Q_obs[valid].sum()
Q_sim_sum = Q_modelled[valid].sum()
PET_sum = PET[valid].sum()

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


### Plots
# 0. Abflusskomponenten (mittlerer Jahresgang), nur einmal und als erster Plot
comp = pd.DataFrame({
    "Q_obs": Q_obs,
    "Q_modelled": Q_modelled,
    "Q_fast": Q_fast,
    "Q_interflow": Q_interflow,
    "Q_baseflow": Q_baseflow,
    "Icemelt": Icemelt_catchment,
    "Schnee-Outflow": Outflow,
}, index=dates)

monthly = comp.groupby(comp.index.month).mean()
print(monthly.round(2))

ax = monthly[["Q_fast", "Q_interflow", "Q_baseflow", "Icemelt"]].plot(
    kind="bar", stacked=True, figsize=(10, 4), alpha=0.7)
ax.plot(range(12), monthly["Q_obs"], color="black", marker="o", label="Q_obs")
ax.set_xticklabels(range(1, 13), rotation=0)
ax.set_xlabel("Monat");
ax.set_ylabel("mm/d")
ax.legend()
plt.tight_layout();
plt.show()

# 1. Hydrologisches Jahr definieren und Tag des Jahres berechnen (falls noch nicht geschehen)
data['hydro_year'] = data.index.map(lambda x: int(x.year + 1) if x.month >= 10 else int(x.year))
def get_hydro_day(row):
    h_year = int(row['hydro_year'])
    start_date = pd.Timestamp(year=h_year - 1, month=10, day=1)
    return (row.name - start_date).days + 1

data['hydro_day'] = data.apply(get_hydro_day, axis=1)

# Dem DataFrame die Variablen zuweisen, falls noch nicht passiert
data['Q_modelled'] = Q_modelled
data['Q_obs'] = Q_obs

# 2. Schleife über jedes einzelne hydrologische Jahr
for hydro_year, group in data.groupby('hydro_year'):
    # Nur Jahre mit nahezu vollständigen Daten plotten (mind. 350 Tage)
    if len(group) > 350:
        plt.figure(figsize=(10, 4))

        # Beobachteter Abfluss (Q_obs)
        plt.plot(group['hydro_day'], group['Q_obs'], label='Beobachtet ($Q_{obs}$)', color='black', linewidth=1.5,
                 alpha=0.8)

        # Modellierter Abfluss (Q_modelled)
        plt.plot(group['hydro_day'], group['Q_modelled'], label='Modelliert ($Q_{modelled}$)', color='red',
                 linewidth=1.5)

        # Beschriftungen und Layout
        plt.xlabel("Tag des hydrologischen Jahres (1. Okt = Tag 1)", fontsize=10)
        plt.ylabel("Abfluss (mm/d)", fontsize=10)
        plt.title(f"Hydrologisches Jahr {hydro_year} (1. Okt {hydro_year - 1} – 30. Sep {hydro_year})", fontsize=12)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.xlim(1, 366)
        plt.tight_layout()

        plt.show()