import numpy as np

def calculate_quick_runoff(p_eff, S_prev, S_max, beta=1.5):
    """
    Calculates the quick runoff and the remaining infiltration component
    for a single time step.

    Parameters:
    - p_eff : float -> Effective precipitation in the current time step (mm/d)
    - S_prev : float -> Previous soil moisture storage (mm)
    - S_max : float -> Maximum storage capacity (mm)
    - beta : float -> Shape parameter for saturation excess runoff

    Returns:
    - p_fast : float -> Quick surface runoff (mm/d)
    - p_infil : float -> Water that infiltrates into the soil (mm/d)
    """

    # 1. calculate the current saturation level of the soil (0.0 to 1.0)
    if S_max > 0:
        saturation = min(1.0, max(0.0, S_prev / S_max))
    else:
        saturation = 0.0

    # 2. Determine the share of quick runoff (non-linear, via beta)
    q_fast_fraction = saturation ** beta

    # 3. Partition
    p_fast = p_eff * q_fast_fraction
    p_infil = p_eff * (1.0 - q_fast_fraction)

    return p_fast, p_infil