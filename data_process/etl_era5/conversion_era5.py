"""ERA5 -> PROMICE AWS conversion functions.

Pure numpy/pandas-friendly transformations that turn raw ERA5 columns
(as appended by ``align_era5.py``) into AWS-comparable values.

All formulas and unit conventions are documented in
``conversion_era5.md`` (sibling file). Inputs may be scalars, numpy
arrays, or pandas Series; outputs follow the input type.

ERA5 unit reminders:
    t2m, d2m, skt   : K
    sp              : Pa
    u10, v10        : m s-1
    ssrd, strd,
    ssr,  str       : J m-2 per hour (hourly accumulation)
    mslhf, msshf    : W m-2 (mean flux; verify per-dataset)

Sign convention: downward-positive.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# Unit-only conversions
# --------------------------------------------------------------------------- #


def celsius_from_kelvin(t_K):
    """K -> degC. Applies to ``t2m``, ``d2m``, ``skt``."""
    return t_K - 273.15


def hpa_from_pa(p_Pa):
    """Pa -> hPa. Applies to ``sp``."""
    return p_Pa / 100.0


def wm2_from_jm2_hourly(j_per_m2):
    """Hourly accumulated J m-2 -> mean W m-2. Applies to ssrd/strd/ssr/str."""
    return j_per_m2 / 3600.0


# --------------------------------------------------------------------------- #
# Direct ERA5 -> AWS column conversions
# --------------------------------------------------------------------------- #


def t_aws_from_t2m(t2m_K):
    """ERA5 ``t2m`` (K) -> AWS ``t_u`` / ``t_l`` / ``t_i`` (degC)."""
    return celsius_from_kelvin(t2m_K)


def p_aws_from_sp(sp_Pa):
    """ERA5 ``sp`` (Pa) -> AWS ``p_u`` / ``p_l`` (hPa)."""
    return hpa_from_pa(sp_Pa)


def p_i_aws_from_sp(sp_Pa):
    """ERA5 ``sp`` (Pa) -> AWS ``p_i`` (hPa minus 1000)."""
    return hpa_from_pa(sp_Pa) - 1000.0


def t_surf_from_skt(skt_K):
    """ERA5 ``skt`` (K) -> AWS ``t_surf`` (degC)."""
    return celsius_from_kelvin(skt_K)


def dsr_from_ssrd(ssrd_Jm2):
    """ERA5 ``ssrd`` (J m-2 hr-1) -> AWS ``dsr`` / ``dsr_cor`` (W m-2)."""
    return wm2_from_jm2_hourly(ssrd_Jm2)


def dlr_from_strd(strd_Jm2):
    """ERA5 ``strd`` (J m-2 hr-1) -> AWS ``dlr`` (W m-2)."""
    return wm2_from_jm2_hourly(strd_Jm2)


# --------------------------------------------------------------------------- #
# Humidity helpers (Magnus formulation; saturation vapor pressure in hPa)
# --------------------------------------------------------------------------- #


def e_sat_water_hpa(T_C):
    """Saturation vapor pressure over water, hPa. T in degC."""
    return 6.112 * np.exp(17.62 * T_C / (243.12 + T_C))


def e_sat_ice_hpa(T_C):
    """Saturation vapor pressure over ice, hPa. T in degC."""
    return 6.112 * np.exp(22.46 * T_C / (272.62 + T_C))


def relative_humidity_water_percent(t2m_K, d2m_K):
    """RH over water (%). AWS twin for plain ``rh_u`` / ``rh_l`` / ``rh_i``."""
    e = e_sat_water_hpa(celsius_from_kelvin(d2m_K))
    e_sat = e_sat_water_hpa(celsius_from_kelvin(t2m_K))
    return 100.0 * e / e_sat


def relative_humidity_water_from_celsius(t2m_C, d2m_C):
    """RH over water (%) from already-°C inputs. AWS twin for plain ``rh_u``.

    Same physics as ``relative_humidity_water_percent`` but takes the °C columns
    written by ``etl_era5_point`` directly (no °C->K round trip).
    """
    return 100.0 * e_sat_water_hpa(d2m_C) / e_sat_water_hpa(t2m_C)


def relative_humidity_ice_or_water_percent(t2m_K, d2m_K):
    """RH using saturation over ice when T<0 degC, else over water (%).

    AWS twin for ``rh_*_wrt_ice_or_water``.
    """
    T_C = celsius_from_kelvin(t2m_K)
    Td_C = celsius_from_kelvin(d2m_K)
    e = e_sat_water_hpa(Td_C)  # vapor pressure from dewpoint is always over water
    e_sat = np.where(T_C < 0.0, e_sat_ice_hpa(T_C), e_sat_water_hpa(T_C))
    return 100.0 * e / e_sat


def specific_humidity(d2m_K, sp_Pa):
    """Specific humidity (kg/kg) from dewpoint and surface pressure.

    AWS twin for ``qh_u`` / ``qh_l``.
    """
    e_Pa = 100.0 * e_sat_water_hpa(celsius_from_kelvin(d2m_K))
    return 0.622 * e_Pa / (sp_Pa - 0.378 * e_Pa)


# --------------------------------------------------------------------------- #
# Wind
# --------------------------------------------------------------------------- #


def wind_speed(u10, v10):
    """Horizontal wind speed (m s-1) at 10 m. AWS twin: ``wspd_*``."""
    return np.hypot(u10, v10)


def wind_direction_met(u10, v10):
    """Meteorological wind direction (degrees from, 0=N, clockwise).

    AWS twin: ``wdir_*``.
    """
    return (270.0 - np.degrees(np.arctan2(v10, u10))) % 360.0


def wind_log_profile(wspd_10m, z_target, z0):
    """Reduce 10 m wind speed to ``z_target`` using a neutral log profile.

    ``z0`` is the surface roughness length (m). Typical values:
        snow         ~ 1e-4
        melting ice  ~ 1e-3
    """
    return wspd_10m * np.log(z_target / z0) / np.log(10.0 / z0)


# --------------------------------------------------------------------------- #
# Upwelling radiation (proxies via downward - net)
# --------------------------------------------------------------------------- #


def upwelling_shortwave(ssrd_Jm2, ssr_Jm2):
    """ERA5 ``ssrd - ssr`` -> AWS ``usr`` / ``usr_cor`` (W m-2). Proxy."""
    return wm2_from_jm2_hourly(ssrd_Jm2 - ssr_Jm2)


def upwelling_longwave(strd_Jm2, str_Jm2):
    """ERA5 ``strd - str`` -> AWS ``ulr`` (W m-2). Proxy."""
    return wm2_from_jm2_hourly(strd_Jm2 - str_Jm2)


def upwelling_shortwave_from_wm2(ssrd_wm2, ssr_wm2):
    """``ssrd - ssr`` on already-W/m2 caches -> AWS ``usr`` (W m-2). Proxy.

    Same physics as ``upwelling_shortwave`` but takes the W/m2 columns written
    by ``etl_era5_point`` directly (no J->W round trip), for ``derive_era5_point``.
    """
    return ssrd_wm2 - ssr_wm2


def upwelling_longwave_from_wm2(strd_wm2, str_wm2):
    """``strd - str`` on already-W/m2 caches -> AWS ``ulr`` (W m-2). Proxy.

    Same physics as ``upwelling_longwave`` but takes the W/m2 columns written
    by ``etl_era5_point`` directly, for ``derive_era5_point``.
    """
    return strd_wm2 - str_wm2


# --------------------------------------------------------------------------- #
# Turbulent fluxes
# --------------------------------------------------------------------------- #


def surface_latent_heat_flux(slhf, is_mean=True):
    """ERA5 latent heat flux -> AWS ``dlhf_*`` (W m-2).

    ``is_mean=True``  : input is the mean-flux variant (W m-2), passthrough.
    ``is_mean=False`` : input is the accumulated variant (J m-2 hr-1).
    Verify per dataset.
    """
    return slhf if is_mean else wm2_from_jm2_hourly(slhf)


def surface_sensible_heat_flux(sshf, is_mean=True):
    """ERA5 sensible heat flux -> AWS ``dshf_*`` (W m-2)."""
    return sshf if is_mean else wm2_from_jm2_hourly(sshf)
