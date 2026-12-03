import astropy.units as u
import numpy as np


def get_miscentering(ra_true, dec_true, ra_meas, dec_meas, z_lens, cosmo):
    """get miscentering
    given ra and dec of a measured and true detections, compute the miscentering in Mpc/h
    tbd: which direction is RA, and is it along x or y?
    """
    dA_lens = cosmo.angular_diameter_distance(z_lens).value
    h = cosmo.h

    # take geometric mean of dec
    scale = np.sqrt(
        np.cos(dec_meas * u.deg.to(u.rad)) * np.cos(dec_true * u.deg.to(u.rad))
    )
    delta_ra = (ra_meas - ra_true) * u.deg.to(u.rad) * scale

    dx = delta_ra * dA_lens * h

    delta_dec = (dec_meas - dec_true) * u.deg.to(u.rad)

    dy = delta_dec * dA_lens * h

    return dx, dy

def optical_mass_proxy(LumBfunc,h):
    """Optical mass proxy from the Popesso et al. 2005 r-band L_op–M200 relation
    (E sample, Appendix A: alpha=0.94, beta=-0.24), with two adaptations:
    1. converts L from h^-2 Lsun (GAMA LumBfunc) to Lsun for the given h
    2. rescales the relation from Popesso's h=0.7 to arbitrary h

    Returns log10(M200 / Msun) for that h. Add log10(h) for h^-1 Msun.
    """
    alpha=0.94
    beta=-0.24
    logL = np.log10(np.asarray(LumBfunc, dtype=float)/h**2 )
    logh = np.log10(h/0.7)
    logM = ((logL - 12) + (2 - alpha)*logh - beta) / alpha + 14.
    return logM

def mass_from_density(r_mid, density):
    """mass from density.
    Integrate density profile to get mass profile
    """
    integrand = 4.0 * np.pi * density * r_mid**2

    mass = np.zeros(len(r_mid), dtype=float)
    # cumulative trapezoidal integration
    mass[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r_mid))
    return mass

def mass_from_density_edges(r_edges, density):

    if r_edges.shape[0] != density.shape[0] + 1:
        raise ValueError("r_edges must have len(density) + 1 entries")
    shell_vol = 4.0 / 3.0 * np.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
    # inner sphere r < r_edges[0] is not covered by the profile
    return np.cumsum(density * shell_vol)
