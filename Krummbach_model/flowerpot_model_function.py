import numpy as np


def run_flowerpot_model(P_eff, PET_remaining, k=0.1010, S0=0.0):
    """
    Linear model (Flowerpot) for soil water balance.
    """
    n_steps = len(P_eff)
    S = np.zeros(n_steps)
    Q = np.zeros(n_steps)
    ET_soil = np.zeros(n_steps)

    S_prev = S0

    for t in range(n_steps):
        p_eff = 0.0 if np.isnan(P_eff[t]) else P_eff[t]
        pet_rem = 0.0 if np.isnan(PET_remaining[t]) else PET_remaining[t]

        # Discharge from the storage at the beginning of the time step.
        Q[t] = k * S_prev

        # Available storage after runoff and effective precipitation
        S_available = max(0.0, S_prev - Q[t] + p_eff)

        # Actual evaporation from the storage tank
        ET_soil[t] = min(pet_rem, S_available)

        # New Meter Reading
        S[t] = S_available - ET_soil[t]
        S_prev = S[t]

    return Q, S, ET_soil