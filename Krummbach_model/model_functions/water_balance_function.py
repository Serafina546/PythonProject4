import numpy as np


def print_water_balance(P, Q_obs, Q_sim, PET, ET_sim, Icemelt, Snow_extra, label=""):
    """
    Water balance with snow correction (Variant B).

    P          : Precipitation from the data (uncorrected, mm/d)
    Q_obs      : Observed runoff (mm/d)
    Q_sim      : Simulated runoff (mm/d)
    PET        : Potential evapotranspiration (mm/d)
    ET_sim     : Simulated actual evapotranspiration = interception + soil (mm/d)
    Icemelt    : Ice melt, relative to the catchment area (mm/d)
    Snow_extra : Additional snow introduced via the snowfall correction factor (sfcf) (mm/d)
    """

    P_korr = P + Snow_extra

    # 1) Comparison with observation: only days with valid Q_obs and Q_sim
    valid = np.isfinite(Q_obs) & np.isfinite(Q_sim)
    n_days = valid.sum()
    ny = n_days / 365.25

    print(f"\n===== Wasserbilanz {label} =====")
    print(f"Tage gesamt              : {len(Q_obs)}")
    print(f"Fehlende Q_obs-Tage      : {np.isnan(Q_obs).sum()}")
    print(f"Gültige Tage             : {n_days} ({ny:.1f} Jahre)")

    P_s, Pk_s = P[valid].sum(), P_korr[valid].sum()
    Qo_s, Qs_s = Q_obs[valid].sum(), Q_sim[valid].sum()
    PET_s = np.nansum(PET[valid])
    Ice_s = Icemelt[valid].sum()

    print("\n-- Vergleich mit Beobachtung (nur gültige Tage), mm/Jahr --")
    print(f"P (Daten, unkorrigiert)       : {P_s / ny:6.0f}")
    print(f"P korrigiert (P + Schneekorr.): {Pk_s / ny:6.0f}   (Faktor {Pk_s / P_s:.3f})")
    print(f"Q_obs                         : {Qo_s / ny:6.0f}")
    print(f"Q_sim                         : {Qs_s / ny:6.0f}")
    print(f"PET                           : {PET_s / ny:6.0f}")
    print(f"Eisschmelze                   : {Ice_s / ny:6.0f}")
    print(f"Q_obs / P_korr                : {Qo_s / Pk_s:.2f}")
    print(f"Q_sim / P_korr                : {Qs_s / Pk_s:.2f}")
    print(f"P_korr + Eis - Q_obs (≈ reale ET, beob.): {(Pk_s + Ice_s - Qo_s) / ny:6.0f}")

    # 2) Simulated balance across all days (must balance out within the model)
    ny_all = len(P) / 365.25
    inp = P_korr.sum() + Icemelt.sum()
    out = Q_sim.sum() + ET_sim.sum()
    print("\n-- Simulierte Bilanz (alle Tage), mm/Jahr --")
    print(f"Input : P_korr + Eisschmelze  : {inp / ny_all:6.0f}")
    print(f"Output: Q_sim                 : {Q_sim.sum() / ny_all:6.0f}")
    print(f"Output: ET_sim (Interz.+Boden): {ET_sim.sum() / ny_all:6.0f}   "
          f"<- Ziel ca. 250-400 mm/Jahr")
    print(f"Rest = Speicheränderung       : {(inp - out) / ny_all:6.0f}   "
          f"(Schnee, Boden, Grundwasser; sollte klein sein)")
    print(f"ET_sim / PET                  : {ET_sim.sum() / np.nansum(PET):.2f}")