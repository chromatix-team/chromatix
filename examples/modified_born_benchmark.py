"""
Benchmark of the modified Born series for a sphere of polystyrene in water.

Reports the time for a solve and for a gradient with respect to all voxels, and
the error of the extinction cross section with respect to Mie theory:

    python examples/modified_born_benchmark.py --sizes 64 128 192
"""

import argparse
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import spherical_jn, spherical_yn

import chromatix.functional as cf
from chromatix.experimental.modified_born_series import (
    Sample,
    add_absorbing_bc,
    solve,
)

WAVELENGTH = 0.532
N_SPHERE = 1.59
N_WATER = 1.33


def mie_extinction_efficiency(x: float, m: float) -> float:
    """Extinction efficiency for size parameter ``x`` and relative index ``m``."""
    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 10))
    j, dj = spherical_jn(n, x), spherical_jn(n, x, True)
    jm, djm = spherical_jn(n, m * x), spherical_jn(n, m * x, True)
    h, dh = j + 1j * spherical_yn(n, x), dj + 1j * spherical_yn(n, x, True)
    psi, d_psi, xi, d_xi = x * j, j + x * dj, x * h, h + x * dh
    psi_m, d_psi_m = m * x * jm, jm + m * x * djm
    a = (m * psi_m * d_psi - psi * d_psi_m) / (m * psi_m * d_xi - xi * d_psi_m)
    b = (psi_m * d_psi - m * psi * d_psi_m) / (psi_m * d_xi - m * xi * d_psi_m)
    return float(2 / x**2 * np.sum((2 * n + 1) * (a + b).real))


def make_sphere(size: int, dx: float, radius: float) -> jnp.ndarray:
    """Permittivity of a sphere, averaged over 4 x 4 x 4 points in each voxel."""
    axis = (jnp.arange(size) - size / 2) * dx
    offsets = dx * ((jnp.arange(4) + 0.5) / 4 - 0.5)
    squares = (axis[:, None] + offsets) ** 2
    filled = jnp.zeros((size, size, size))
    for z, y, x in np.ndindex(4, 4, 4):
        r_sq = squares[:, z, None, None] + squares[:, y, None] + squares[:, x]
        filled += (r_sq < radius**2) / 64
    return N_WATER**2 + (N_SPHERE**2 - N_WATER**2) * filled


def timed(fn, *args):
    """Returns the output and the time of the second, already compiled, call."""
    jax.block_until_ready(fn(*args))
    start = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    return out, time.perf_counter() - start


def benchmark(
    size: int, dx: float, boundary: float, tol: float, use_bicgstab: bool
) -> str:
    radius = 0.4 * size * dx
    permittivity = make_sphere(size, dx, radius)
    amplitude = jnp.array([0.0, 0.0, 1.0])
    field = cf.plane_wave(
        (size, size), dx, WAVELENGTH, power=None, amplitude=amplitude, scalar=False
    )

    def simulate(permittivity):
        sample = Sample(permittivity, dx, N_WATER)
        sample = add_absorbing_bc(sample, axis=(0, 1, 2), thickness=boundary)
        return solve(sample, field, maxiter=20000, tol=tol, use_bicgstab=use_bicgstab)

    def loss_fn(permittivity):
        return jnp.sum(simulate(permittivity).intensity[-1, size // 2, size // 2])

    out, solve_time = timed(eqx.filter_jit(simulate), permittivity)
    _, grad_time = timed(eqx.filter_jit(jax.grad(loss_fn)), permittivity)

    # Optical theorem: extinction is the work done by the incident field.
    k0 = 2 * jnp.pi / WAVELENGTH
    incident = jnp.exp(1j * k0 * N_WATER * dx * jnp.arange(size))[:, None, None]
    work = jnp.sum((permittivity - N_WATER**2) * out.u[..., 2] * incident.conj()).imag
    extinction = k0 / N_WATER * float(work) * dx**3 / (jnp.pi * radius**2)
    expected = mie_extinction_efficiency(
        float(k0 * N_WATER * radius), N_SPHERE / N_WATER
    )
    total = size + 2 * int(boundary / dx)
    name = "BiCGStab" if use_bicgstab else "fixed-point"
    return (
        f"| {size}^3 ({total}^3) | {2 * radius:.2f} | {name} | {solve_time:.3f} "
        f"| {grad_time:.3f} | {extinction:.4f} | {expected:.4f} "
        f"| {extinction / expected - 1:+.2%} |"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--dx", type=float, default=0.05)
    parser.add_argument("--boundary", type=float, default=1.5)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()
    print(f"JAX {jax.__version__} on {jax.devices()[0].device_kind}")
    print(
        "| Voxels (with boundary) | Diameter (um) | Solver | Solve (s) "
        "| Gradient (s) | Extinction | Mie | Error |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for size in args.sizes:
        for use_bicgstab in (False, True):
            row = benchmark(size, args.dx, args.boundary, args.tol, use_bicgstab)
            print(row, flush=True)


if __name__ == "__main__":
    main()
