"""International Standard Atmosphere (troposphere + lower stratosphere) and Sutherland viscosity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GAMMA_AIR = 1.4                      # ratio of specific heats, dry air
GAS_CONSTANT_AIR = 287.05            # J/(kg K), dry air
GRAVITY = 9.80665                    # m/s^2, standard gravity (ISO 2533)
LAPSE_RATE = -0.0065                 # K/m, ISA troposphere
TROPOPAUSE_ALTITUDE = 11_000.0       # m, start of the isothermal layer
ISOTHERMAL_TOP_ALTITUDE = 20_000.0   # m, model upper limit (values are clamped above)
SUTHERLAND_C1 = 1.458e-6             # kg/(m s K^0.5), Sutherland's law (ISA / US Std. Atm. 1976)
SUTHERLAND_S = 110.4                 # K, Sutherland temperature


@dataclass(frozen=True)
class AtmosphereState:
    """Air properties at one altitude (scalars or arrays of identical shape)."""

    temperature: float | np.ndarray      # K
    pressure: float | np.ndarray         # Pa
    density: float | np.ndarray          # kg/m^3
    speed_of_sound: float | np.ndarray   # m/s
    dynamic_viscosity: float | np.ndarray  # Pa s


def sutherland_viscosity(temperature: float | np.ndarray) -> float | np.ndarray:
    """Dynamic viscosity of air (Pa s) from Sutherland's law."""
    t = np.asarray(temperature, dtype=float)
    mu = SUTHERLAND_C1 * t**1.5 / (t + SUTHERLAND_S)
    return float(mu) if mu.ndim == 0 else mu


def speed_of_sound(temperature: float | np.ndarray) -> float | np.ndarray:
    """Speed of sound (m/s) of dry air at the given temperature."""
    a = np.sqrt(GAMMA_AIR * GAS_CONSTANT_AIR * np.asarray(temperature, dtype=float))
    return float(a) if a.ndim == 0 else a


def _temperature_and_pressure(altitude: np.ndarray, t0: float, p0: float) -> tuple[np.ndarray, np.ndarray]:
    """Temperature and pressure for the two ISA layers, altitude clamped to [0, 20 km]."""
    h = np.clip(altitude, 0.0, ISOTHERMAL_TOP_ALTITUDE)
    exponent = -GRAVITY / (LAPSE_RATE * GAS_CONSTANT_AIR)
    h_tropo = np.minimum(h, TROPOPAUSE_ALTITUDE)
    temperature = t0 + LAPSE_RATE * h_tropo
    pressure = p0 * (temperature / t0) ** exponent
    above = h - h_tropo
    pressure = pressure * np.exp(-GRAVITY * above / (GAS_CONSTANT_AIR * temperature))
    return temperature, pressure


def isa(altitude_m: float | np.ndarray, base_temperature: float = 288.15,
        base_pressure: float = 101325.0) -> AtmosphereState:
    """ISA state at geometric altitude (m) above a sea-level base temperature/pressure.

    Scalar input gives float fields, array input gives arrays of the same shape.
    """
    h = np.asarray(altitude_m, dtype=float)
    temperature, pressure = _temperature_and_pressure(h, base_temperature, base_pressure)
    density = pressure / (GAS_CONSTANT_AIR * temperature)
    fields = (temperature, pressure, density, speed_of_sound(temperature), sutherland_viscosity(temperature))
    if h.ndim == 0:
        return AtmosphereState(*(float(v) for v in fields))
    return AtmosphereState(*(np.asarray(v, dtype=float) for v in fields))
