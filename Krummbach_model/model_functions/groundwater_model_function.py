'''import numpy as np


def run_groundwater_model(
        Percolation,
        k_gw=0.001,
        alpha=1.0,
        loss_fraction=0.0,
        S_gw0=50.0):
    """
    Gesättigte Zone (Grundwasserspeicher): Berechnet Basisabfluss (Baseflow)
    und optionale Tiefenversickerung (Deep Percolation Loss).

    Parameter:
    - Percolation : np.array -> Zufluss aus der Bodenzone (mm/d)
    - k_gw : float -> Rezessionskoeffizient des Grundwassers
    - alpha : float -> Nicht-Linearität (1.0 = linearer Speicher, >1.0 = nicht-linear)
    - loss_fraction : float -> Anteil (0.0 bis 1.0), der in tiefe Aquifere verloren geht
    - S_gw0 : float -> Anfangsfüllstand des Grundwassers (mm)
    """
    n_steps = len(Percolation)
    S_gw = np.zeros(n_steps)
    Q_baseflow = np.zeros(n_steps)
    GW_loss = np.zeros(n_steps)

    S_gw_prev = S_gw0

    for t in range(n_steps):
        perc = 0.0 if np.isnan(Percolation[t]) else Percolation[t]

        # 1. Grundwasserneubildung (Recharge) abzüglich Tiefenverlust
        GW_loss[t] = perc * loss_fraction
        recharge = perc * (1.0 - loss_fraction)

        S_available = S_gw_prev + recharge

        # 2. Basisabfluss (Baseflow) - linear (alpha=1) oder nicht-linear (alpha>1)
        q_pot = k_gw * (S_available ** alpha)
        Q_baseflow[t] = min(q_pot, S_available)  # Kann nicht mehr auslaufen als vorhanden
        S_available -= Q_baseflow[t]

        # 3. Speicher-Update
        S_gw[t] = max(0.0, S_available)
        S_gw_prev = S_gw[t]

    return Q_baseflow, S_gw, GW_loss'''



import numpy as np


def run_groundwater_model(
        Percolation,
        k_gw=0.0706,
        alpha=1.0,
        loss_fraction=0.0,
        S_gw0=50.0):
    """
    Gesättigte Zone (EIN Grundwasserspeicher): Berechnet Basisabfluss (Baseflow)
    und optionale Tiefenversickerung (Deep Percolation Loss).
    (Alte Version, bleibt zum Vergleich erhalten.)

    Parameter:
    - Percolation : np.array -> Zufluss aus der Bodenzone (mm/d)
    - k_gw : float -> Rezessionskoeffizient des Grundwassers
    - alpha : float -> Nicht-Linearität (1.0 = linearer Speicher, >1.0 = nicht-linear)
    - loss_fraction : float -> Anteil (0.0 bis 1.0), der in tiefe Aquifere verloren geht
    - S_gw0 : float -> Anfangsfüllstand des Grundwassers (mm)
    """
    n_steps = len(Percolation)
    S_gw = np.zeros(n_steps)
    Q_baseflow = np.zeros(n_steps)
    GW_loss = np.zeros(n_steps)

    S_gw_prev = S_gw0

    for t in range(n_steps):
        perc = 0.0 if np.isnan(Percolation[t]) else Percolation[t]

        # 1. Grundwasserneubildung (Recharge) abzüglich Tiefenverlust
        GW_loss[t] = perc * loss_fraction
        recharge = perc * (1.0 - loss_fraction)

        S_available = S_gw_prev + recharge

        # 2. Basisabfluss (Baseflow) - linear (alpha=1) oder nicht-linear (alpha>1)
        q_pot = k_gw * (S_available ** alpha)
        Q_baseflow[t] = min(q_pot, S_available)  # Kann nicht mehr auslaufen als vorhanden
        S_available -= Q_baseflow[t]

        # 3. Speicher-Update
        S_gw[t] = max(0.0, S_available)
        S_gw_prev = S_gw[t]

    return Q_baseflow, S_gw, GW_loss


def run_groundwater_model_2(
        Percolation,
        k_fast=0.05,
        k_slow=0.005,
        frac_slow=0.5,
        S_fast0=0.0,
        S_slow0=100.0):
    """
    NEU: Gesättigte Zone mit ZWEI parallelen linearen Grundwasserspeichern.

    Die Perkolation aus dem Boden wird aufgeteilt:
      - Anteil (1 - frac_slow) -> schneller Speicher (Tage bis Wochen, Sommerdynamik)
      - Anteil frac_slow       -> langsamer Speicher (Monate, Winter-Basisabfluss)

    Mittlere Verweilzeit eines linearen Speichers = 1 / k (Tage):
      k_fast = 0.05  -> ca. 20 Tage
      k_slow = 0.005 -> ca. 200 Tage

    Parameter:
    - Percolation : np.array -> Zufluss aus der Bodenzone (mm/d)
    - k_fast      : float -> Rezessionskoeffizient schneller Speicher (1/d)
    - k_slow      : float -> Rezessionskoeffizient langsamer Speicher (1/d)
    - frac_slow   : float -> Anteil der Perkolation in den langsamen Speicher (0 bis 1)
    - S_fast0     : float -> Anfangsfüllstand schneller Speicher (mm)
    - S_slow0     : float -> Anfangsfüllstand langsamer Speicher (mm)

    Returns:
    - Q_baseflow : np.array -> gesamter Basisabfluss = Q_gw_fast + Q_gw_slow (mm/d)
    - Q_gw_fast  : np.array -> Abfluss aus dem schnellen Speicher (mm/d)
    - Q_gw_slow  : np.array -> Abfluss aus dem langsamen Speicher (mm/d)
    - S_fast     : np.array -> Füllstand schneller Speicher (mm)
    - S_slow     : np.array -> Füllstand langsamer Speicher (mm)
    """
    n_steps = len(Percolation)
    Q_gw_fast = np.zeros(n_steps)
    Q_gw_slow = np.zeros(n_steps)
    S_fast = np.zeros(n_steps)
    S_slow = np.zeros(n_steps)

    S_f = S_fast0
    S_s = S_slow0

    for t in range(n_steps):
        perc = 0.0 if np.isnan(Percolation[t]) else Percolation[t]

        # 1. Aufteilung der Grundwasserneubildung
        S_f += perc * (1.0 - frac_slow)
        S_s += perc * frac_slow

        # 2. Abfluss aus beiden Speichern (linear)
        Q_gw_fast[t] = min(k_fast * S_f, S_f)
        Q_gw_slow[t] = min(k_slow * S_s, S_s)
        S_f -= Q_gw_fast[t]
        S_s -= Q_gw_slow[t]

        # 3. Speicher-Update
        S_fast[t] = max(0.0, S_f)
        S_slow[t] = max(0.0, S_s)
        S_f, S_s = S_fast[t], S_slow[t]

    Q_baseflow = Q_gw_fast + Q_gw_slow
    return Q_baseflow, Q_gw_fast, Q_gw_slow, S_fast, S_slow


