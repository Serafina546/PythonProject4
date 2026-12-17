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

        # Interception-threshold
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
        Interception with a threshold value.

        If T, T_snow, and T_rain are specified, only the RAIN component of the precipitation
        is intercepted. Snowfall passes through and enters the snowpack entirely.
        If these parameters are not provided, the function behaves as it did previously (accounting for total precipitation).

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