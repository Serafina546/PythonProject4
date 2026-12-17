''' worked well without the dynamaic snow function.
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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

P = pd.Series(P).fillna(0.0).to_numpy()

### Parameter aus der Kalibrierung laden
with open("best_params.json") as f:
    bp = json.load(f)
if "k_gw_slow" not in bp:
    raise KeyError("best_params.json enthält noch keine Parameter für den langsamen "
                   "Grundwasserspeicher. Bitte zuerst die neue Kalibrierung laufen lassen.")
print("Geladene Parameter:")
for name, val in bp.items():
    print(f"  {name:16s}: {val:.4f}")

# Feste (nicht kalibrierte) Parameter
DDF_ICE = 7.0
Q_WINTER_INIT = 0.7   # mm/d, Startwert langsamer GW-Speicher = Q_WINTER_INIT / k_gw_slow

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
check_bands(BANDS, z_ref=Z_REF)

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
snow_params = dict(T_snow=bp["T_snow"], T_rain=bp["T_rain"], m_f=bp["m_f"],
                   T_T=0.0, sfcf=bp["sfcf"])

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

## 5. Groundwater model (ÄNDERUNG: schneller + langsamer Speicher)
Q_baseflow, Q_gw_fast, Q_gw_slow, S_gw_fast, S_gw_slow = run_groundwater_model_2(
    Percolation=Percolation,
    k_fast=bp["k_gw"],
    k_slow=bp["k_gw_slow"],
    frac_slow=bp["frac_slow"],
    S_fast0=0.0,
    S_slow0=Q_WINTER_INIT / bp["k_gw_slow"])

## 6. Gesamtabfluss (Summe aus allen Abflusskomponenten)
Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment

## 7. Wasserbilanz (ganze Zeitreihe)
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
    "GW schnell": Q_gw_fast,
    "GW langsam": Q_gw_slow,
    "Icemelt": Icemelt_catchment,
    "Schnee-Outflow": Outflow,
}, index=dates)

# nur Tage mit gültigem Q_obs, damit Q_obs und Simulation denselben Zeitraum abdecken
ok = comp["Q_obs"].notna()
monthly = comp[ok].groupby(comp.index[ok].month).mean()
print(monthly.round(2))

ax = monthly[["Q_fast", "Q_interflow", "GW schnell", "GW langsam", "Icemelt"]].plot(
    kind="bar", stacked=True, figsize=(10, 4), alpha=0.8,
    color=["tab:blue", "tab:orange", "yellowgreen", "darkgreen", "tab:red"])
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
    if len(group) > 350:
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

'''
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib.dates as mdates

from model_functions.PET_model_function import calculate_hargreaves_pet
from model_functions.interception_model_function import run_interception_model
from model_functions.flowerpot_quick_runoff_model_function import run_flowerpot_model
from model_functions.groundwater_model_function import run_groundwater_model_2
from model_functions.elevation_bands_function import run_elevation_bands, check_bands
from model_functions.water_balance_function import print_water_balance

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

### load parameters from calibration
with open("best_params.json") as f:
    bp = json.load(f)
if "m_f_amp" not in bp:
    raise KeyError("best_params.json stammt noch von einer alten Kalibrierung (m_f_amp fehlt). "
                   "Bitte zuerst die neue Kalibrierung laufen lassen.")
print("Geladene Parameter:")
for name, val in bp.items():
    print(f"  {name:16s}: {val:.4f}")

# fixed parameters (not calibrated)
DDF_ICE = 7.0
Q_WINTER_INIT = 0.7   # mm/d, initial value slow GW-Storage = Q_WINTER_INIT / k_gw_slow

# Elevation bands: (lower boundaries, upper boundaries, area km², glacial aria km²)
# Area estimated, so that the sum = 19 km² and mean elevation ≈ 2271 m (CAMELS-CH)
BAND_LIMITS = [
    (1800, 2200, 9.0, 0.0),
    (2200, 2600, 7.0, 0.0),
    (2600, 3000, 3.0, 0.1249),
]
BANDS = [{"z": (z_min + z_max) / 2, "area": area, "glacier_area": g_area}
         for z_min, z_max, area, g_area in BAND_LIMITS]

Z_REF = 2271.0                    # mean elevation according to CAMELS-CH
check_bands(BANDS, z_ref=Z_REF)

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
    icept_threshold=bp["icept_threshold"],
    T=T_mean, T_snow=bp["T_snow"], T_rain=bp["T_rain"])

## 3. snow model and glacial melt per elevation band
# with seasonal melt factor
snow_params = dict(T_snow=bp["T_snow"], T_rain=bp["T_rain"], m_f=bp["m_f"],
                   T_T=0.0, sfcf=bp["sfcf"],
                   m_f_amp=bp["m_f_amp"], doy=dates.day_of_year.values)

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

## 5. Groundwater model
Q_baseflow, Q_gw_fast, Q_gw_slow, S_gw_fast, S_gw_slow = run_groundwater_model_2(
    Percolation=Percolation,
    k_fast=bp["k_gw"],
    k_slow=bp["k_gw_slow"],
    frac_slow=bp["frac_slow"],
    S_fast0=0.0,
    S_slow0=Q_WINTER_INIT / bp["k_gw_slow"])

## 6. Total runoff (Sum of all runoff-components)
Q_modelled = Q_fast + Q_interflow + Q_baseflow + Icemelt_catchment

## 7. Water balance (entire time series)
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
# 0. Runoff components (mean annual cycle)
comp = pd.DataFrame({
    "Q_obs": Q_obs,
    "Q_modelled": Q_modelled,
    "Quick runoff": Q_fast,
    "Interflow": Q_interflow,
    "Baseflow (fast groundwater)": Q_gw_fast,
    "Baseflow (slow groundwater)": Q_gw_slow,
    "Ice melt": Icemelt_catchment,
    "Snow outflow": Outflow,
}, index=dates)

# only days with valid Q_obs, so that Q_obs and the simulation cover the same time series
ok = comp["Q_obs"].notna()
monthly = comp[ok].groupby(comp.index[ok].month).mean()
print(monthly.round(2))

ax = monthly[["Quick runoff", "Interflow", "Baseflow (fast groundwater)", "Baseflow (slow groundwater)", "Ice melt"]].plot(
    kind="bar", stacked=True, figsize=(10, 4), alpha=0.8,
    color=["tab:blue", "tab:orange", "yellowgreen", "darkgreen", "tab:red"])
ax.plot(range(12), monthly["Q_obs"], color="black", marker="o", label="Observed runoff ($Q_{obs}$)")
ax.set_xticklabels(range(1, 13), rotation=0)
ax.set_xlabel("Month")
ax.set_ylabel("Runoff (mm/d)")
ax.legend()
plt.tight_layout()
plt.show()

# 1. Define hydrological year
data['hydro_year'] = data.index.map(lambda x: int(x.year + 1) if x.month >= 10 else int(x.year))

data['Q_modelled'] = Q_modelled
data['Q_obs'] = Q_obs

# 2. Loop for every hydrological year
for hydro_year, group in data.groupby('hydro_year'):
    if len(group) > 350:
<<<<<<< HEAD
        plt.figure(figsize=(10, 4))
        plt.plot(group['hydro_day'], group['Q_obs'], label='Observed ($Q_{obs}$)',
                 color='black', linewidth=1.5, alpha=0.8)
        plt.plot(group['hydro_day'], group['Q_modelled'], label='Simulated ($Q_{sim}$)',
                 color='red', linewidth=1.5)
        plt.xlabel("Day of hydrological year (1 Oct = day 1)", fontsize=10)
        plt.ylabel("Runoff (mm/d)", fontsize=10)
        plt.title(f"Hydrological year {hydro_year} (1 Oct {hydro_year - 1} – 30 Sep {hydro_year})",
                  fontsize=12)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.xlim(1, 366)
        plt.tight_layout()
=======
        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(group.index, group['Q_obs'], label='Observed ($Q_{obs}$)',
                color='black', linewidth=1.5, alpha=0.8)
        ax.plot(group.index, group['Q_modelled'], label='Modelled ($Q_{modelled}$)',
                color='red', linewidth=1.5)

        # x-axis: months instead of hydrological day
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.set_xlim(pd.Timestamp(year=hydro_year - 1, month=10, day=1),
                    pd.Timestamp(year=hydro_year, month=9, day=30))

        ax.set_xlabel("Month", fontsize=10)
        ax.set_ylabel("Discharge (mm/d)", fontsize=10)
        ax.set_title(f"Hydrological year {hydro_year} "
                     f"(1 Oct {hydro_year - 1} – 30 Sep {hydro_year})", fontsize=12)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)

        fig.tight_layout()
>>>>>>> 91c93e9c5ca19488d7b0d8808abdd52e4d20d67f
        plt.show()