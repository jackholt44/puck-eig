"""Endpoint measurements in cm, with angles supplied in degrees."""

import numpy as np


def peak_displacement_cm(theta_deg, m, mu, J=2.0, g=9.81):
    """Peak uphill travel, before any possible slide back.

    The initial speed is J/m. Constant opposing acceleration combines
    friction and gravity along the incline. Stopping distance is v²/(2a)
    in metres, hence the factor 100. Inputs broadcast like NumPy arrays.
    """
    theta = np.deg2rad(theta_deg)
    return 100 * J**2 / (2 * g * np.square(m) * (mu * np.cos(theta) + np.sin(theta)))


def observe(rng, theta_deg, sigma_cm, m, mu):
    """Add endpoint noise in cm. Reuse the caller's generator across draws."""
    return rng.normal(peak_displacement_cm(theta_deg, m, mu), sigma_cm)
