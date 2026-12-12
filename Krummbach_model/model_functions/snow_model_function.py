'''
old/orginial version from our snow model
import numpy as np
def run_snow_model(P, T, T_snow=1.5000, T_rain=3.0000, m_f=3.2460, T_T=0.0, SWE0=0.0):
    """
    P : np.array -> Precipitation (mm/d)
    T : np.array -> Mean daily temperature (°C)
    T_snow : float -> Temperature below which 100% snow falls
    T_rain : float -> Temperature above which 100% rain falls
    m_f : float -> Degree-day melt factor [mm/(°C * day)]
    T_T : float -> Threshold temperature for melt
    SWE0 : float -> Initial SWE at the start

    Returns:

    SWE_mod : np.array -> Simulated snow water equivalent
    Outflow : np.array -> Total outflow from the snowpack (rain + melt)
    P_snow  : np.array -> Snow fraction of precipitation
    P_rain  : np.array -> Rain fraction of precipitation
    Melt    : np.array -> Daily melt
    """
    n = len(P)

    # Arrays for Outputs
    SWE_mod = np.zeros(n)
    P_snow = np.zeros(n)
    P_rain = np.zeros(n)
    Melt = np.zeros(n)
    Outflow = np.zeros(n)

    SWE_prev = SWE0

    for t in range(n):
        # 1. Rain/Snow Separation
        if T[t] <= T_snow:
            snow_fraction = 1.0
        elif T[t] >= T_rain:
            snow_fraction = 0.0
        else:
            snow_fraction = (T_rain - T[t]) / (T_rain - T_snow)

        P_snow[t] = P[t] * snow_fraction
        P_rain[t] = P[t] * (1.0 - snow_fraction)

        # 2. Potential Melt (Degree-Day Method)
        if T[t] > T_T:
            potential_melt = m_f * (T[t] - T_T)
        else:
            potential_melt = 0.0

        # 3. SWE Water Balance & Melt
        available_snow = SWE_prev + P_snow[t]
        Melt[t] = min(potential_melt, available_snow)
        SWE_mod[t] = available_snow - Melt[t]

        # 4. Total Outflow (Rainfall + Meltwater)
        Outflow[t] = P_rain[t] + Melt[t]

        # Update for time step t+1
        SWE_prev = SWE_mod[t]

    return SWE_mod, Outflow, P_snow, P_rain, Melt'''

''' worked well without the dynamic snow function
import numpy as np

# Numba macht die Zeitschleife ca. 50-100x schneller. Falls numba nicht installiert ist,
# läuft der Code ganz normal (nur langsamer) weiter.
try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


@njit(cache=True)
def _snow_kernel(P, T, T_snow, T_rain, m_f, T_T, SWE0, sfcf):
    n = len(P)
    SWE_mod = np.zeros(n)
    P_snow = np.zeros(n)
    P_rain = np.zeros(n)
    Melt = np.zeros(n)
    Outflow = np.zeros(n)

    SWE_prev = SWE0

    for t in range(n):
        p = 0.0 if np.isnan(P[t]) else P[t]

        # 1. Regen/Schnee-Trennung (linearer Übergang zwischen T_snow und T_rain)
        if T[t] <= T_snow:
            snow_fraction = 1.0
        elif T[t] >= T_rain or T_rain <= T_snow:
            # T_rain <= T_snow: kein Übergangsbereich -> scharfe Schwelle bei T_snow
            snow_fraction = 0.0
        else:
            snow_fraction = (T_rain - T[t]) / (T_rain - T_snow)

        # Variante B: nur der Schneeanteil wird mit sfcf korrigiert
        P_snow[t] = p * snow_fraction * sfcf
        P_rain[t] = p * (1.0 - snow_fraction)

        # 2. Potenzielle Schmelze (Grad-Tag-Verfahren)
        if T[t] > T_T:
            potential_melt = m_f * (T[t] - T_T)
        else:
            potential_melt = 0.0

        # 3. Schneebilanz und Schmelze
        available_snow = SWE_prev + P_snow[t]
        Melt[t] = min(potential_melt, available_snow)
        SWE_mod[t] = available_snow - Melt[t]

        # 4. Gesamtabgabe (Regen + Schmelzwasser)
        Outflow[t] = P_rain[t] + Melt[t]

        SWE_prev = SWE_mod[t]

    return SWE_mod, Outflow, P_snow, P_rain, Melt


def run_snow_model(P, T, T_snow=1.5000, T_rain=3.0000, m_f=3.2460, T_T=0.0, SWE0=0.0,
                   sfcf=1.0):
    """
    Grad-Tag-Schneemodell mit Schneekorrekturfaktor (Variante B).

    Parameter
    ---------
    P      : np.array -> Niederschlag (mm/d)
    T      : np.array -> Tagesmitteltemperatur (°C)
    T_snow : float -> Temperatur, unter der 100 % Schnee fällt
    T_rain : float -> Temperatur, über der 100 % Regen fällt
    m_f    : float -> Grad-Tag-Faktor [mm/(°C * d)]
    T_T    : float -> Schwellentemperatur für Schmelze (°C)
    SWE0   : float -> Anfangs-Schneewasseräquivalent (mm)
    sfcf   : float -> Schneekorrekturfaktor (snowfall correction factor).
             Multipliziert nur den Schneeanteil des Niederschlags. 1.0 = keine Korrektur.

    Returns
    -------
    SWE_mod, Outflow, P_snow (korrigiert), P_rain, Melt  (alle np.array)
    """
    return _snow_kernel(np.asarray(P, dtype=np.float64), np.asarray(T, dtype=np.float64),
                        float(T_snow), float(T_rain), float(m_f), float(T_T),
                        float(SWE0), float(sfcf))

'''

import numpy as np

# Numba macht die Zeitschleife ca. 50-100x schneller. Falls numba nicht installiert ist,
# läuft der Code ganz normal (nur langsamer) weiter.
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

        # 1. Regen/Schnee-Trennung (linearer Übergang zwischen T_snow und T_rain)
        if T[t] <= T_snow:
            snow_fraction = 1.0
        elif T[t] >= T_rain or T_rain <= T_snow:
            # T_rain <= T_snow: kein Übergangsbereich -> scharfe Schwelle bei T_snow
            snow_fraction = 0.0
        else:
            snow_fraction = (T_rain - T[t]) / (T_rain - T_snow)

        # Variante B: nur der Schneeanteil wird mit sfcf korrigiert
        P_snow[t] = p * snow_fraction * sfcf
        P_rain[t] = p * (1.0 - snow_fraction)

        # 2. Potenzielle Schmelze (Grad-Tag-Verfahren)
        # NEU: saisonaler Schmelzfaktor. Maximum am 21. Juni (Tag 172),
        # Minimum am 21. Dezember. Bildet den Einfluss der Sonneneinstrahlung nach.
        m_f_t = m_f + m_f_amp * np.sin(2.0 * np.pi * (doy[t] - 81.0) / 365.0)
        if m_f_t < 0.0:
            m_f_t = 0.0

        if T[t] > T_T:
            potential_melt = m_f_t * (T[t] - T_T)
        else:
            potential_melt = 0.0

        # 3. Schneebilanz und Schmelze
        available_snow = SWE_prev + P_snow[t]
        Melt[t] = min(potential_melt, available_snow)
        SWE_mod[t] = available_snow - Melt[t]

        # 4. Gesamtabgabe (Regen + Schmelzwasser)
        Outflow[t] = P_rain[t] + Melt[t]

        SWE_prev = SWE_mod[t]

    return SWE_mod, Outflow, P_snow, P_rain, Melt


def run_snow_model(P, T, T_snow=1.5000, T_rain=3.0000, m_f=3.2460, T_T=0.0, SWE0=0.0,
                   sfcf=1.0, doy=None, m_f_amp=0.0):
    """
    Grad-Tag-Schneemodell mit Schneekorrekturfaktor und saisonalem Schmelzfaktor.

    Parameter
    ---------
    P       : np.array -> Niederschlag (mm/d)
    T       : np.array -> Tagesmitteltemperatur (°C)
    T_snow  : float -> Temperatur, unter der 100 % Schnee fällt
    T_rain  : float -> Temperatur, über der 100 % Regen fällt
    m_f     : float -> mittlerer Grad-Tag-Faktor [mm/(°C * d)]
    T_T     : float -> Schwellentemperatur für Schmelze (°C)
    SWE0    : float -> Anfangs-Schneewasseräquivalent (mm)
    sfcf    : float -> Schneekorrekturfaktor. Multipliziert nur den Schneeanteil. 1.0 = keine Korrektur.
    doy     : np.array -> Tag des Jahres (1-366), nötig für den saisonalen Schmelzfaktor
    m_f_amp : float -> NEU: Amplitude des saisonalen Schmelzfaktors [mm/(°C * d)].
              m_f(t) = m_f + m_f_amp * sin(2*pi*(doy - 81)/365)
              -> am 21. Juni m_f + m_f_amp, am 21. Dezember m_f - m_f_amp.
              0.0 = konstanter Schmelzfaktor wie bisher.

    Returns
    -------
    SWE_mod, Outflow, P_snow (korrigiert), P_rain, Melt  (alle np.array)
    """
    P = np.asarray(P, dtype=np.float64)
    if doy is None:
        doy = np.zeros(len(P))
        m_f_amp = 0.0
    return _snow_kernel(P, np.asarray(T, dtype=np.float64),
                        float(T_snow), float(T_rain), float(m_f), float(T_T),
                        float(SWE0), float(sfcf),
                        np.asarray(doy, dtype=np.float64), float(m_f_amp))