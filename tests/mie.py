"""Analytical solutions for the scattering of a plane wave by round objects."""

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp, spherical_jn, spherical_yn


def cylinder_mie(
    z: np.ndarray,
    y: np.ndarray,
    radius: float,
    n_cylinder: float,
    k0: float,
    polarization: str,
) -> np.ndarray:
    """
    Calculates the total electric field for the plane wave ``exp(1j * k0 * z)``
    which is incident on an infinite cylinder along the x axis, in vacuum.

    See e.g. Bohren & Huffman, Absorption and Scattering of Light by Small
    Particles, chapter 8.4. We use the ``exp(-1j * omega * t)`` convention.

    Args:
        z: The z coordinates relative to the axis of the cylinder.
        y: The y coordinates relative to the axis of the cylinder.
        radius: The radius of the cylinder.
        n_cylinder: The refractive index of the cylinder.
        k0: The vacuum wavenumber.
        polarization: The incident polarization, either ``"x"`` or ``"y"``.

    Returns:
        The ``(z y x)`` components of the electric field on the last axis.
    """
    r, phi = np.hypot(z, y), np.arctan2(y, z)
    r = np.maximum(r, 1e-9 * radius)
    inside = r < radius
    size, m = k0 * radius, n_cylinder
    # Continuity of d/dr of E_x, and of (d/dr) / permittivity of H_x
    slope = m if polarization == "x" else 1 / m

    # The field component along the cylinder, and its derivatives
    axial, d_r, d_phi = (np.zeros(r.shape, dtype=complex) for _ in range(3))
    max_order = int(np.ceil(m * size + 4 * (m * size) ** (1 / 3) + 10))
    for n in range(-max_order, max_order + 1):
        J_m, dJ_m = jv(n, m * size), slope * jvp(n, m * size)
        H, dH = hankel1(n, size), h1vp(n, size)
        scattered = -(jv(n, size) * dJ_m - jvp(n, size) * J_m) / (H * dJ_m - dH * J_m)
        internal = (jv(n, size) * dH - jvp(n, size) * H) / (J_m * dH - dJ_m * H)

        r_out, r_in = k0 * np.where(inside, radius, r), k0 * m * r
        radial = np.where(
            inside,
            internal * jv(n, r_in),
            jv(n, r_out) + scattered * hankel1(n, r_out),
        )
        d_radial = k0 * np.where(
            inside,
            m * internal * jvp(n, r_in),
            jvp(n, r_out) + scattered * h1vp(n, r_out),
        )
        phase = 1j**n * np.exp(1j * n * phi)
        axial += phase * radial
        d_r += phase * d_radial
        d_phi += 1j * n * phase * radial

    if polarization == "x":
        return np.stack([np.zeros_like(axial), np.zeros_like(axial), axial], axis=-1)

    # The incident H is along -x, and E = 1j / (k0 * permittivity) * curl(H)
    d_z = np.cos(phi) * d_r - np.sin(phi) / r * d_phi
    d_y = np.sin(phi) * d_r + np.cos(phi) / r * d_phi
    prefactor = -1j / (k0 * np.where(inside, m**2, 1.0))
    return np.stack([-prefactor * d_y, prefactor * d_z, np.zeros_like(axial)], axis=-1)


def sphere_extinction_efficiency(radius: float, n_sphere: float, k0: float) -> float:
    """
    Calculates the extinction efficiency of a sphere in vacuum, i.e. its
    extinction cross section divided by ``pi * radius**2``.

    See Bohren & Huffman, Absorption and Scattering of Light by Small Particles,
    equations 4.53 and 4.62.
    """
    x, m = k0 * radius, n_sphere
    n = np.arange(1, int(np.ceil(x + 4 * x ** (1 / 3) + 10)))

    def psi(z: float) -> tuple[np.ndarray, np.ndarray]:
        j = spherical_jn(n, z)
        return z * j, j + z * spherical_jn(n, z, derivative=True)

    psi_x, d_psi_x = psi(x)
    psi_mx, d_psi_mx = psi(m * x)
    y = spherical_yn(n, x)
    xi, d_xi = psi_x + 1j * x * y, d_psi_x + 1j * (y + x * spherical_yn(n, x, True))
    a = (m * psi_mx * d_psi_x - psi_x * d_psi_mx) / (m * psi_mx * d_xi - xi * d_psi_mx)
    b = (psi_mx * d_psi_x - m * psi_x * d_psi_mx) / (psi_mx * d_xi - m * xi * d_psi_mx)
    return float(2 / x**2 * np.sum((2 * n + 1) * (a + b).real))
