'''
import numpy as np
from snow_model_function import run_snow_model
from Glacial_melt_function import glacier_melt

def adjust_temperature(T, z_ref, z_band, lapse=-0.0065):
    """
    Calculate temperature from reference elevation based on elevation from a band.
    T       : Temperature- time series at reference elevation (°C)
    z_ref   : Reference height (m a.sl.), medium eleveation of catchment
    z_band  : average elevation of a band (m a.sl.)
    lapse   : Temperature gradient (°C/m), Standard -0.0065 = -0.65 °C / 100 m
    """
    T = np.asarray(T, dtype=float)
    return T + lapse * (z_band - z_ref)

def precipitation_factors(bands, z_ref, p_grad=0.0005):
    """
    Calculate precipitation factors per band
    p_grad : relative Zunahme pro Meter (0.0005 = +5 % pro 100 m)
    Die Faktoren werden so normiert, dass das flächengewichtete Mittel = 1 ist.
    So bleibt der Gebietsniederschlag (und damit die Wasserbilanz) unverändert;
    es wird nur umverteilt: oben mehr, unten weniger.
    """
    z = np.array([b["z"] for b in bands], dtype=float)
    area = np.array([b["area"] for b in bands], dtype=float)
    f = 1.0 + p_grad * (z - z_ref)
    f = np.maximum(f, 0.0)                       # keine negativen Faktoren
    f = f / np.sum(f * area / area.sum())        # Normierung auf Gebietsmittel = 1
    return f

def check_bands(bands, z_ref=None, tol=50.0):
    """ Simple plausibility for the definition of the band"""
    area = np.array([b["area"] for b in bands], dtype=float)
    g_area = np.array([b.get("glacier_area", 0.0) for b in bands], dtype=float)
    z = np.array([b["z"] for b in bands], dtype=float)

    if np.any(area <= 0):
        raise ValueError("Each band needs a positive area.")
    if np.any(g_area < 0) or np.any(g_area > area):
        raise ValueError("Glacier area per band has to be betwen 0 and band area.")

    z_mean = np.sum(z * area) / area.sum()
    if z_ref is not None and abs(z_mean - z_ref) > tol:
        print(f"Warning: area weighed band elevation ({z_mean:.0f} m) deviates from "
              f"z_ref ({z_ref:.0f} m). The average temperature of the region does not remains the same.")
    return z_mean

def run_elevation_bands(P, P_net, T, bands, z_ref, snow_params, ddf_ice=7.0, T0=0.0,
                        lapse=-0.0065, p_grad=0.0005, initial_states=None):
    """
    Calculate snow and glacier model per elevation band and sum up area weighed.
    Input
    -----
    P              : Precipitation (areal mean, without Interception) -> for glacier
    P_net          : Net precipitation after interception (areal mean) -> for snow model
    T              : Temperature (areal mean, is valid for hight z_ref)
    bands          : List of n Dicts, e.g. {"z": 2600, "area": 20.0, "glacier_area": 0.5}
                     z = average band elevation (m), area / glacier_area in km²
    z_ref          : reference eleveation of the input data (avereage elevation of catchment)
    snow_params    : Snow parameter without SWE0 (z.B. T_snow, T_rain, m_f, T_T)
    initial_states : None or Dict with Lists "SWE" and "SWE_glacier" (one value per band)
    Output (Dict)
    -------------
    Outflow            : Snow-/Rain-outflow, regarding the catchment (mm/d)
    Icemelt_catchment  : Ice melt, regarding the catchment (mm/d)
    SWE                : area weighted snow cover regarding the catchment (mm)
    T_bands, Outflow_bands, SWE_bands : values per band (Plots/Control)
    final_states       : End state per band (for next period)
    """

    P = np.asarray(P, dtype=float)
    P_net = np.asarray(P_net, dtype=float)
    T = np.asarray(T, dtype=float)
    n = len(T)
    n_bands = len(bands)

    snow_params = {k: v for k, v in snow_params.items() if k != "SWE0"}

    if initial_states is None:
        initial_states = {"SWE": [0.0] * n_bands, "SWE_glacier": [0.0] * n_bands}

    area = np.array([b["area"] for b in bands], dtype=float)
    catchment_area = area.sum()
    p_fac = precipitation_factors(bands, z_ref, p_grad)

    Outflow = np.zeros(n)
    Icemelt_catchment = np.zeros(n)
    SWE = np.zeros(n)
    T_bands = np.zeros((n_bands, n))
    Outflow_bands = np.zeros((n_bands, n))
    SWE_bands = np.zeros((n_bands, n))
    final_states = {"SWE": [], "SWE_glacier": []}

    for j, b in enumerate(bands):
        weight = b["area"] / catchment_area
        g_area = b.get("glacier_area", 0.0)

        T_b = adjust_temperature(T, z_ref, b["z"], lapse)
        P_b = P * p_fac[j]
        P_net_b = P_net * p_fac[j]

        # snow in band (whole band area)
        SWE_b, Outflow_b, _, _, _ = run_snow_model(
            P=P_net_b, T=T_b, SWE0=initial_states["SWE"][j], **snow_params)

        Outflow += Outflow_b * weight
        SWE += SWE_b * weight

        # glacier in band
        if g_area > 0:
            SWE_g, _, Icemelt_c = glacier_melt(
                P=P_b, T=T_b,
                glacier_area=g_area,
                catchment_area=catchment_area,
                ddf_ice=ddf_ice, T0=T0,
                snow_params={**snow_params, "SWE0": initial_states["SWE_glacier"][j]})
            Icemelt_catchment += Icemelt_c
            final_states["SWE_glacier"].append(SWE_g[-1])
        else:
            final_states["SWE_glacier"].append(0.0)

        final_states["SWE"].append(SWE_b[-1])
        T_bands[j] = T_b
        Outflow_bands[j] = Outflow_b
        SWE_bands[j] = SWE_b

    return {
        "Outflow": Outflow,
        "Icemelt_catchment": Icemelt_catchment,
        "SWE": SWE,
        "T_bands": T_bands,
        "Outflow_bands": Outflow_bands,
        "SWE_bands": SWE_bands,
        "final_states": final_states,
    }
'''

import numpy as np
from model_functions.snow_model_function import run_snow_model
from model_functions.Glacial_melt_function import glacier_melt


def adjust_temperature(T, z_ref, z_band, lapse=-0.0065):
    """
    Calculate temperature from reference elevation based on elevation from a band.
    T       : Temperature- time series at reference elevation (°C)
    z_ref   : Reference height (m a.sl.), medium eleveation of catchment
    z_band  : average elevation of a band (m a.sl.)
    lapse   : Temperature gradient (°C/m), Standard -0.0065 = -0.65 °C / 100 m
    """
    T = np.asarray(T, dtype=float)
    return T + lapse * (z_band - z_ref)


def precipitation_factors(bands, z_ref, p_grad=0.0005):
    """
    Calculate precipitation factors per band
    p_grad : relative Zunahme pro Meter (0.0005 = +5 % pro 100 m)
    Die Faktoren werden so normiert, dass das flächengewichtete Mittel = 1 ist.
    So bleibt der Gebietsniederschlag (und damit die Wasserbilanz) unverändert;
    es wird nur umverteilt: oben mehr, unten weniger.
    """
    z = np.array([b["z"] for b in bands], dtype=float)
    area = np.array([b["area"] for b in bands], dtype=float)
    f = 1.0 + p_grad * (z - z_ref)
    f = np.maximum(f, 0.0)                       # keine negativen Faktoren
    f = f / np.sum(f * area / area.sum())        # Normierung auf Gebietsmittel = 1
    return f


def check_bands(bands, z_ref=None, tol=50.0):
    """ Simple plausibility for the definition of the band"""
    area = np.array([b["area"] for b in bands], dtype=float)
    g_area = np.array([b.get("glacier_area", 0.0) for b in bands], dtype=float)
    z = np.array([b["z"] for b in bands], dtype=float)

    if np.any(area <= 0):
        raise ValueError("Each band needs a positive area.")
    if np.any(g_area < 0) or np.any(g_area > area):
        raise ValueError("Glacier area per band has to be betwen 0 and band area.")

    z_mean = np.sum(z * area) / area.sum()
    if z_ref is not None and abs(z_mean - z_ref) > tol:
        print(f"Warning: area weighed band elevation ({z_mean:.0f} m) deviates from "
              f"z_ref ({z_ref:.0f} m). The average temperature of the region does not remains the same.")
    return z_mean


def run_elevation_bands(P, P_net, T, bands, z_ref, snow_params, ddf_ice=7.0, T0=0.0,
                        lapse=-0.0065, p_grad=0.0005, initial_states=None):
    """
    Calculate snow and glacier model per elevation band and sum up area weighed.
    Input
    -----
    P              : Precipitation (areal mean, without Interception) -> for glacier
    P_net          : Net precipitation after interception (areal mean) -> for snow model
    T              : Temperature (areal mean, is valid for hight z_ref)
    bands          : List of n Dicts, e.g. {"z": 2600, "area": 20.0, "glacier_area": 0.5}
                     z = average band elevation (m), area / glacier_area in km²
    z_ref          : reference eleveation of the input data (avereage elevation of catchment)
    snow_params    : Snow parameter without SWE0 (z.B. T_snow, T_rain, m_f, T_T, sfcf)
                     sfcf wird automatisch an das Schneemodell im Band UND auf dem Gletscher
                     weitergegeben.
    initial_states : None or Dict with Lists "SWE" and "SWE_glacier" (one value per band)
    Output (Dict)
    -------------
    Outflow            : Snow-/Rain-outflow, regarding the catchment (mm/d)
    Icemelt_catchment  : Ice melt, regarding the catchment (mm/d)
    SWE                : area weighted snow cover regarding the catchment (mm)
    Snow_extra         : ÄNDERUNG (Variante B): durch sfcf zusätzlich eingebrachter Schnee,
                         bezogen auf das Einzugsgebiet (mm/d) -> für die Wasserbilanz
    T_bands, Outflow_bands, SWE_bands : values per band (Plots/Control)
    final_states       : End state per band (for next period)
    """

    P = np.asarray(P, dtype=float)
    P_net = np.asarray(P_net, dtype=float)
    T = np.asarray(T, dtype=float)
    n = len(T)
    n_bands = len(bands)

    snow_params = {k: v for k, v in snow_params.items() if k != "SWE0"}
    sfcf = snow_params.get("sfcf", 1.0)

    if initial_states is None:
        initial_states = {"SWE": [0.0] * n_bands, "SWE_glacier": [0.0] * n_bands}

    area = np.array([b["area"] for b in bands], dtype=float)
    catchment_area = area.sum()
    p_fac = precipitation_factors(bands, z_ref, p_grad)

    Outflow = np.zeros(n)
    Icemelt_catchment = np.zeros(n)
    SWE = np.zeros(n)
    Snow_extra = np.zeros(n)
    T_bands = np.zeros((n_bands, n))
    Outflow_bands = np.zeros((n_bands, n))
    SWE_bands = np.zeros((n_bands, n))
    final_states = {"SWE": [], "SWE_glacier": []}

    for j, b in enumerate(bands):
        weight = b["area"] / catchment_area
        g_area = b.get("glacier_area", 0.0)

        T_b = adjust_temperature(T, z_ref, b["z"], lapse)
        P_b = P * p_fac[j]
        P_net_b = P_net * p_fac[j]

        # snow in band (whole band area)
        SWE_b, Outflow_b, P_snow_b, _, _ = run_snow_model(
            P=P_net_b, T=T_b, SWE0=initial_states["SWE"][j], **snow_params)

        Outflow += Outflow_b * weight
        SWE += SWE_b * weight

        # ÄNDERUNG (Variante B): zusätzlicher Schnee durch sfcf.
        # P_snow_b ist bereits korrigiert (= P_snow_roh * sfcf),
        # daher ist der Zuschlag P_snow_b * (sfcf - 1) / sfcf.
        if sfcf > 0:
            Snow_extra += P_snow_b * (sfcf - 1.0) / sfcf * weight

        # glacier in band
        # (Der Schnee auf dem Gletscher wird nur gebraucht, um zu bestimmen, wann das Eis
        #  frei liegt. Regen und Schneeschmelze der Gletscherfläche laufen bereits über
        #  das Schneemodell des ganzen Bandes. sfcf gilt über snow_params auch hier.)
        if g_area > 0:
            SWE_g, _, Icemelt_c = glacier_melt(
                P=P_b, T=T_b,
                glacier_area=g_area,
                catchment_area=catchment_area,
                ddf_ice=ddf_ice, T0=T0,
                snow_params={**snow_params, "SWE0": initial_states["SWE_glacier"][j]})
            Icemelt_catchment += Icemelt_c
            final_states["SWE_glacier"].append(SWE_g[-1])
        else:
            final_states["SWE_glacier"].append(0.0)

        final_states["SWE"].append(SWE_b[-1])
        T_bands[j] = T_b
        Outflow_bands[j] = Outflow_b
        SWE_bands[j] = SWE_b

    return {
        "Outflow": Outflow,
        "Icemelt_catchment": Icemelt_catchment,
        "SWE": SWE,
        "Snow_extra": Snow_extra,
        "T_bands": T_bands,
        "Outflow_bands": Outflow_bands,
        "SWE_bands": SWE_bands,
        "final_states": final_states,
    }