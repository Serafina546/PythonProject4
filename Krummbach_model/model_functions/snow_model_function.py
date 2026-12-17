import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


@njit(cache=True)
def _snow_kernel(P, T, T_snow, T_rain, m_f, T_T, SWE0, sfcf, doy, m_f_amp):
    n = len(P)
    SWE_mod = np.zeros(n)
    P_snow = np.zeros(n)
    P_rain = np.zeros(n)
    Melt = np.zeros(n)
    Outflow = np.zeros(n)

    SWE_prev = SWE0

    for t in range(n):
        p = 0.0 if np.isnan(P[t]) else P[t]

        # 1. Rain/snow separation (linear transition between T_snow and T_rain)
        if T[t] <= T_snow:
            snow_fraction = 1.0
        elif T[t] >= T_rain or T_rain <= T_snow:
            # T_rain <= T_snow: no transition range -> sharp threshold at T_snow
            snow_fraction = 0.0
        else:
            snow_fraction = (T_rain - T[t]) / (T_rain - T_snow)

        P_snow[t] = p * snow_fraction * sfcf
        P_rain[t] = p * (1.0 - snow_fraction)

        # 2. Potential melt (degree-day method)
        # Seasonal melt factor. Maximum on June 21 (day 172),
        # minimum on December 21. Simulates the influence of solar radiation.
        m_f_t = m_f + m_f_amp * np.sin(2.0 * np.pi * (doy[t] - 81.0) / 365.0)
        if m_f_t < 0.0:
            m_f_t = 0.0

        if T[t] > T_T:
            potential_melt = m_f_t * (T[t] - T_T)
        else:
            potential_melt = 0.0

        # 3. Snow balance and melting
        available_snow = SWE_prev + P_snow[t]
        Melt[t] = min(potential_melt, available_snow)
        SWE_mod[t] = available_snow - Melt[t]

        # 4. Total outflow (snow and rain)
        Outflow[t] = P_rain[t] + Melt[t]

        SWE_prev = SWE_mod[t]

    return SWE_mod, Outflow, P_snow, P_rain, Melt


def run_snow_model(P, T, T_snow=1.5000, T_rain=3.0000, m_f=3.2460, T_T=0.0, SWE0=0.0,
                   sfcf=1.0, doy=None, m_f_amp=0.0):
    """
    Degree-day snow model with a snow correction factor and a seasonal melt factor.

    Parameters
    P       : np.array -> Precipitation (mm/d)
    T       : np.array -> Daily mean temperature (°C)
    T_snow  : float -> Temperature below which 100% of precipitation falls as snow
    T_rain  : float -> Temperature above which 100% of precipitation falls as rain
    m_f     : float -> Mean degree-day factor [mm/(°C * d)]
    T_T     : float -> Threshold temperature for snowmelt (°C)
    SWE0    : float -> Initial snow water equivalent (mm)
    sfcf    : float -> Snow correction factor. Multiplies only the snow component. 1.0 = no correction.
    doy     : np.array -> Day of the year (1–366), required for the seasonal melt factor
    m_f_amp : float -> NEW: Amplitude of the seasonal melt factor [mm/(°C * d)].
    m_f(t) = m_f + m_f_amp * sin(2*pi*(doy - 81)/365)
    -> On June 21st: m_f + m_f_amp; on December 21st: m_f - m_f_amp.
    0.0 = constant melt factor (as before).

    Returns: SWE_mod, Outflow, P_snow (corrected), P_rain, Melt (all np.array)
    """
    P = np.asarray(P, dtype=np.float64)
    if doy is None:
        doy = np.zeros(len(P))
        m_f_amp = 0.0
    return _snow_kernel(P, np.asarray(T, dtype=np.float64),
                        float(T_snow), float(T_rain), float(m_f), float(T_T),
                        float(SWE0), float(sfcf),
                        np.asarray(doy, dtype=np.float64), float(m_f_amp))