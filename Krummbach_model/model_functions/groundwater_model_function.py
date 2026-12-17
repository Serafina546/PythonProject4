import numpy as np


def run_groundwater_model(
        Percolation,
        k_gw=0.0706,
        alpha=1.0,
        loss_fraction=0.0,
        S_gw0=50.0):
    """"
    Saturated zone (a groundwater reservoir): Calculates baseflow and optional deep percolation loss.

    Parameters:
    - Percolation: np.array -> Inflow from the soil zone (mm/d)
    - k_gw: float -> Groundwater recession coefficient
    - alpha: float -> Non-linearity (1.0 = linear reservoir, >1.0 = non-linear)
    - loss_fraction: float -> Fraction (0.0 to 1.0) lost to deep aquifers
    - S_gw0: float -> Initial groundwater storage level (mm)
    """

    n_steps = len(Percolation)
    S_gw = np.zeros(n_steps)
    Q_baseflow = np.zeros(n_steps)
    GW_loss = np.zeros(n_steps)

    S_gw_prev = S_gw0

    for t in range(n_steps):
        perc = 0.0 if np.isnan(Percolation[t]) else Percolation[t]

        # 1. Groundwater recharge minus deep loss
        GW_loss[t] = perc * loss_fraction
        recharge = perc * (1.0 - loss_fraction)

        S_available = S_gw_prev + recharge

        # 2. Baseflow - linear (alpha=1) oder non-linear (alpha>1)
        q_pot = k_gw * (S_available ** alpha)
        Q_baseflow[t] = min(q_pot, S_available)  # No more can leak out than what is present
        S_available -= Q_baseflow[t]

        # 3. Storage-Update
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
    Saturated zone with two parallel linearen groundwaterstorage

    Percolation from the soil is partitioned as follows:
      - Fraction (1 - frac_slow) -> fast storage (days to weeks, summer dynamics)
      - Fraction frac_slow       -> slow storage (months, winter baseflow)

Mean residence time of a linear reservoir = 1 / k (days):
      k_fast = 0.05  -> approx. 20 days
      k_slow = 0.005 -> approx. 200 days

    Parameters:
    - Percolation : np.array -> Inflow from the soil zone (mm/d)
    - k_fast      : float -> Recession coefficient for the fast-responding reservoir (1/d)
    - k_slow      : float -> Recession coefficient for the slow-responding reservoir (1/d)
    - frac_slow   : float -> Fraction of percolation entering the slow-responding reservoir (0 to 1)
    - S_fast0     : float -> Initial storage level of the fast-responding reservoir (mm)
    - S_slow0     : float -> Initial storage level of the slow-responding reservoir (mm)

    Returns:
    - Q_baseflow : np.array -> total baseflow = Q_gw_fast + Q_gw_slow (mm/d)
    - Q_gw_fast  : np.array -> outflow from the fast-responding storage (mm/d)
    - Q_gw_slow  : np.array -> outflow from the slow-responding storage (mm/d)
    - S_fast     : np.array -> storage level of the fast-responding component (mm)
    - S_slow     : np.array -> storage level of the slow-responding component (mm)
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

        # 1. Distribution of groundwater recharge
        S_f += perc * (1.0 - frac_slow)
        S_s += perc * frac_slow

        # 2. Outflow from both storage units (linear)
        Q_gw_fast[t] = min(k_fast * S_f, S_f)
        Q_gw_slow[t] = min(k_slow * S_s, S_s)
        S_f -= Q_gw_fast[t]
        S_s -= Q_gw_slow[t]

        # 3. Storage-Update
        S_fast[t] = max(0.0, S_f)
        S_slow[t] = max(0.0, S_s)
        S_f, S_s = S_fast[t], S_slow[t]

    Q_baseflow = Q_gw_fast + Q_gw_slow
    return Q_baseflow, Q_gw_fast, Q_gw_slow, S_fast, S_slow


