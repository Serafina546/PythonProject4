''''''
'''
old/original version from our interception model
import numpy as np


def run_interception_model(P, PET, icept_threshold=2.0000): #vor calibrierung 1.5
    n = len(P)
    Icept = np.zeros(n)
    Evap_icept = np.zeros(n)
    Unloading = np.zeros(n)
    PET_transpiration = np.zeros(n)
    P_net = np.zeros(n)

    for t in range(n):
        p_val = 0.0 if np.isnan(P[t]) else P[t]
        pet_val = 0.0 if np.isnan(PET[t]) else PET[t]

        # Interzeption-threshold
        if p_val <= icept_threshold:
            Icept[t] = p_val
        else:
            Icept[t] = icept_threshold

        # evaporation from intercepted water
        Evap_icept[t] = min(pet_val, Icept[t])

        # Unloading
        Unloading[t] = Icept[t] - Evap_icept[t]

        # Reduce PET available for transpiration
        PET_transpiration[t] = max(0.0, pet_val - Evap_icept[t])

        # Precipitation that reaches the ground
        P_net[t] = p_val - Evap_icept[t]

    return P_net, Evap_icept, PET_transpiration, Unloading'''

'''
worked well without the dynmaic snow function

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


@njit(cache=True)
def _interception_kernel(P, PET, icept_threshold):
    n = len(P)
    Icept = np.zeros(n)
    Evap_icept = np.zeros(n)
    Unloading = np.zeros(n)
    PET_transpiration = np.zeros(n)
    P_net = np.zeros(n)

    for t in range(n):
        p_val = 0.0 if np.isnan(P[t]) else P[t]
        pet_val = 0.0 if np.isnan(PET[t]) else PET[t]

        # Interzeption-threshold
        if p_val <= icept_threshold:
            Icept[t] = p_val
        else:
            Icept[t] = icept_threshold

        # evaporation from intercepted water
        Evap_icept[t] = min(pet_val, Icept[t])

        # Unloading
        Unloading[t] = Icept[t] - Evap_icept[t]

        # Reduce PET available for transpiration
        PET_transpiration[t] = max(0.0, pet_val - Evap_icept[t])

        # Precipitation that reaches the ground
        P_net[t] = p_val - Evap_icept[t]

    return P_net, Evap_icept, PET_transpiration, Unloading


def run_interception_model(P, PET, icept_threshold=0.0000):
    return _interception_kernel(np.asarray(P, dtype=np.float64),
                                np.asarray(PET, dtype=np.float64),
                                float(icept_threshold))

'''

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


@njit(cache=True)
def _interception_kernel(P, PET, icept_threshold, T, T_snow, T_rain, rain_only):
    n = len(P)
    Icept = np.zeros(n)
    Evap_icept = np.zeros(n)
    Unloading = np.zeros(n)
    PET_transpiration = np.zeros(n)
    P_net = np.zeros(n)

    for t in range(n):
        p_val = 0.0 if np.isnan(P[t]) else P[t]
        pet_val = 0.0 if np.isnan(PET[t]) else PET[t]

        # NEU: nur der Regenanteil kann interzeptiert werden (Schnee fällt durch)
        if rain_only:
            if T[t] <= T_snow:
                rain_fraction = 0.0
            elif T[t] >= T_rain or T_rain <= T_snow:
                rain_fraction = 1.0
            else:
                rain_fraction = (T[t] - T_snow) / (T_rain - T_snow)
            p_icept = p_val * rain_fraction
        else:
            p_icept = p_val

        # Interzeption-threshold
        if p_icept <= icept_threshold:
            Icept[t] = p_icept
        else:
            Icept[t] = icept_threshold

        # evaporation from intercepted water
        Evap_icept[t] = min(pet_val, Icept[t])

        # Unloading
        Unloading[t] = Icept[t] - Evap_icept[t]

        # Reduce PET available for transpiration
        PET_transpiration[t] = max(0.0, pet_val - Evap_icept[t])

        # Precipitation that reaches the ground
        P_net[t] = p_val - Evap_icept[t]

    return P_net, Evap_icept, PET_transpiration, Unloading


def run_interception_model(P, PET, icept_threshold=0.0000, T=None, T_snow=None, T_rain=None):
    """
    Interzeption mit Schwellenwert.

    NEU: Werden T, T_snow und T_rain angegeben, wird nur der REGEN-Anteil des Niederschlags
    interzeptiert. Schneefall fällt durch und gelangt vollständig in die Schneedecke.
    Ohne diese Angaben verhält sich die Funktion wie bisher (ganzer Niederschlag).

    Returns: P_net, Evap_icept, PET_transpiration, Unloading
    """
    P = np.asarray(P, dtype=np.float64)
    rain_only = T is not None and T_snow is not None and T_rain is not None
    if rain_only:
        T = np.asarray(T, dtype=np.float64)
    else:
        T = np.zeros(len(P))
        T_snow, T_rain = 0.0, 0.0
    return _interception_kernel(P, np.asarray(PET, dtype=np.float64),
                                float(icept_threshold), T,
                                float(T_snow), float(T_rain), rain_only)