import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams["font.family"] = "Arial"

### Linear Storage Model with real precipitation data, for the full length of the time series 01/01/1981- 31/12/2020
# Read CSV file
script_dir = Path(__file__).resolve().parent
csv_path = (script_dir/ "data"/ "CAMELS_CH_obs_based_2244.csv")
data = pd.read_csv(csv_path)

# Use precipitation data from the CSV file [mm/day]
P = data["precipitation(mm/d)"].to_numpy()

# Handling missing precipitation data
P = np.nan_to_num(P, nan=0.0)

# Number of time steps
n_steps = len(P)

### PET: Application of the Hargreaves-Samani method for calculating PET
# Date and temperature data
data["date"] = pd.to_datetime(data["date"])
T_mean = data["temperature_mean(degC)"].to_numpy(dtype=float)
T_min = data["temperature_min(degC)"].to_numpy(dtype=float)
T_max = data["temperature_max(degC)"].to_numpy(dtype=float)

# Latitude of the catchment area (valley floor)
LATITUDE_DEG = 46.230046

# Calendar day of the year
J = data["date"].dt.day_of_year.to_numpy()

# Latitude in radians
phi = np.radians(LATITUDE_DEG)

# Calculating extraterrestrial radiation
dr = 1 + 0.033 * np.cos(2 * np.pi * J / 365)
delta = 0.409 * np.sin(2 * np.pi * J / 365 - 1.39)
ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
Gsc = 0.0820  # MJ m-2 min-1
Ra = ((24 * 60 / np.pi)* Gsc* dr* (ws * np.sin(phi) * np.sin(delta)+ np.cos(phi) * np.cos(delta) * np.sin(ws)))

# Hargreaves-Samani: PET in mm/day
temperature_range = np.maximum(T_max - T_min, 0)
PET = (0.0023* (T_mean + 17.8)* np.sqrt(temperature_range)* 0.408* Ra)

# Avoid negative PET values
PET = np.maximum(PET, 0)

# Do not interpret missing temperature values ​​as zero
invalid = (~np.isfinite(T_mean)| ~np.isfinite(T_min)| ~np.isfinite(T_max))
PET[invalid] = np.nan
print("Mittlere PET:", np.nanmean(PET), "mm/day")
print("Maximale PET:", np.nanmax(PET), "mm/day")


#### Interception
Icept_threshold = 0.25
Icept = np.minimum(P, Icept_threshold)
Evap_icept = np.minimum(PET, Icept)
Unloading = Icept - Evap_icept
P_eff = P - Evap_icept

# Same as in task 2a
# Parameters of the storage model
k = 0.1
S0 = 0.0

# Arrays for storage and discharge
S = np.zeros(n_steps)
Q = np.zeros(n_steps)
S_prev = S0

# Water balance
for t in range(n_steps):
    Q[t] = k * S_prev
    S[t] = S_prev + P[t] - Q[t]
    S_prev = S[t]

# Arrays for storage, outflow, and actual evaporation
S = np.zeros(n_steps)
Q = np.zeros(n_steps)
ET_soil = np.zeros(n_steps)
S_prev = S0

for t in range(n_steps):
    # Outflow from the storage at the beginning of the time step
    Q[t] = k * S_prev

    # Storage based on outflow and effective precipitation
    S_available = max(0.0, S_prev - Q[t] + P_eff[t])

    # Remaining PET after evaporation of intercepted water
    PET_remaining = max(0.0, PET[t] - Evap_icept[t])

    # Actual evaporation from the reservoir
    ET_soil[t] = min(PET_remaining, S_available)

    # New storage
    S[t] = S_available - ET_soil[t]
    S_prev = S[t]

# Load observed outflow from CSV
Q_obs = data["discharge_spec(mm/d)"].to_numpy(dtype=float)

# Date for the x-axis
dates = data["date"]
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(dates, Q, label="Modelled discharge",linewidth=0.7, color="green")
ax.plot(dates, Q_obs, label="Observed discharge",linewidth=0.7, color="black")
ax.set_xlabel("Date")
ax.set_ylabel("Discharge [mm/day]")
ax.set_title("Modelled vs Observed Discharge")
ax.legend(loc="upper left")
ax.grid(axis="y", linestyle="--", alpha=0.4)

# Precipitation on the right y-axis
ax2 = ax.twinx()
ax2.bar(dates, P, width=1.0, color="darkblue",alpha=0.3, label="Precipitation")
ax2.set_ylabel("Precipitation [mm/day]")
ax2.set_ylim(max(1, np.nanmax(P) * 1.2), 0)
fig.tight_layout()
plt.show()