import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from chex import assert_shape
from mie import cylinder_mie, sphere_extinction_efficiency

import chromatix.functional as cf
from chromatix import ChromaticVectorField, VectorField
from chromatix.experimental.modified_born_series import (
    EmptySample,
    Sample,
    Source,
    add_absorbing_bc,
    get_shift_and_scale,
    solve,
)

X_POLARIZED = jnp.array([0.0, 0.0, 1.0])
Y_POLARIZED = jnp.array([0.0, 1.0, 0.0])


def relative_error(u, reference):
    return np.linalg.norm(np.asarray(u) - reference) / np.linalg.norm(reference)


def plane_wave(shape, dx, amplitude, spectrum=1.0):
    return cf.plane_wave(
        shape, dx, spectrum, power=None, amplitude=amplitude, scalar=False
    )


def round_object(shape, dx, radius, n_object, anisotropic=False, oversampling=8):
    """
    Permittivity of a cylinder or sphere in vacuum at the center of the grid. The
    pixels at the edge get the average permittivity, or for the anisotropic case
    the tensor with the harmonic average along the normal of the surface.
    """
    grid = np.asarray(EmptySample(shape, dx).grid)
    subpixels = dx * ((np.arange(oversampling) + 0.5) / oversampling - 0.5)
    offsets = [subpixels if size > 1 else np.zeros(1) for size in shape]
    filled = np.zeros(shape)
    for z in offsets[0]:
        for y in offsets[1]:
            for x in offsets[2]:
                r_sq = np.sum((grid + np.array([z, y, x])) ** 2, axis=-1)
                filled += r_sq < radius**2
    filled /= np.prod([len(offset) for offset in offsets])
    average = 1 + (n_object**2 - 1) * filled
    if not anisotropic:
        return jnp.asarray(average)
    harmonic = 1 / (1 + (1 / n_object**2 - 1) * filled)
    normal = grid / np.maximum(np.linalg.norm(grid, axis=-1, keepdims=True), 1e-9)
    projection = normal[..., :, None] * normal[..., None, :]
    return jnp.asarray(
        average[..., None, None] * np.eye(3)
        + (harmonic - average)[..., None, None] * projection
    )


@pytest.mark.parametrize("amplitude", [X_POLARIZED, Y_POLARIZED])
def test_empty_sample_plane_wave(amplitude):
    field = plane_wave((8, 6), 0.1, amplitude)
    sample = add_absorbing_bc(EmptySample((16, 8, 6), 0.1, 1.33), axis=0, thickness=1.0)
    out = solve(sample, field)
    assert isinstance(out, VectorField)
    assert_shape(out.u, (16, 8, 6, 3))
    expected = jnp.exp(2j * jnp.pi * 1.33 * 0.1 * jnp.arange(16))
    assert jnp.allclose(out.u, expected[:, None, None, None] * amplitude, atol=1e-4)


def test_empty_sample_matches_asm():
    field = cf.gaussian_plane_wave(
        (64, 64), 0.25, 0.5, waist=2.0, amplitude=X_POLARIZED, scalar=False
    )
    sample = EmptySample((9, 64, 64), 0.25, n_background=1.33)
    out = solve(sample, field, pad_width=16)
    expected = cf.asm_propagate(field, 8 * 0.25, 1.33, pad_width=16, mode="same")
    assert relative_error(out.u[-1, ..., 1:], expected.u[..., 1:]) < 1e-3


def test_oblique_plane_wave():
    # The z component follows from the other components, also when it is not given.
    dx, num_y = 0.1, 40
    k = 2 * jnp.pi
    k_y = 2 * k / (num_y * dx)  # periodic in y
    k_z = jnp.sqrt(k**2 - k_y**2)
    field = cf.plane_wave(
        (num_y, 1),
        dx,
        1.0,
        power=None,
        amplitude=Y_POLARIZED,
        kykx=(k_y, 0.0),
        scalar=False,
    )
    sample = add_absorbing_bc(EmptySample((16, num_y, 1), dx), axis=0, thickness=1.0)
    out = solve(sample, field)
    phase = jnp.exp(1j * k_z * dx * jnp.arange(16))[:, None, None]
    assert jnp.allclose(out.u[..., 1], phase * field.u[..., 1], atol=1e-4)
    assert jnp.allclose(out.u[..., 0], -k_y / k_z * out.u[..., 1], atol=1e-4)


@pytest.mark.parametrize("use_bicgstab", [False, True])
def test_current_sheet(use_bicgstab):
    # A sheet with surface current K radiates plane waves with E = -mu_0 * c * K / 2
    dx, position = 1 / 16, 16
    sample = add_absorbing_bc(EmptySample((64, 1, 1), dx), axis=0, thickness=5.0)
    current_density = jnp.zeros((*sample.shape, 3))
    current_density = current_density.at[sample.ROI[0].start + position].set(
        Y_POLARIZED / dx
    )
    source = Source(current_density, 2 * jnp.pi)
    E = solve(sample, source, use_bicgstab=use_bicgstab)[sample.ROI]
    distance = jnp.abs(jnp.arange(64) - position) * dx
    # NOTE: Source assumes distances in micrometers.
    expected = -1e-6 * const.mu_0 * const.c / 2 * jnp.exp(2j * jnp.pi * distance)
    assert relative_error(E[position + 8 :, 0, 0, 1], expected[position + 8 :]) < 1e-2
    assert jnp.allclose(E[..., 0], 0) and jnp.allclose(E[..., 2], 0)


def slab_transmission(n, thickness, k0):
    """Transmission coefficient of a slab in vacuum, between its two interfaces."""
    r = (1 - n) / (1 + n)
    phase = jnp.exp(1j * n * k0 * thickness)
    return (1 - r**2) * phase / (1 - r**2 * phase**2)


def test_birefringent_slab():
    # The optical axis is rotated, so that this needs the full tensor.
    dx, num_slab, angle, n_o, n_e = 1 / 16, 24, 0.4, 1.5, 1.7
    axes = jnp.array(
        [[jnp.cos(angle), jnp.sin(angle)], [-jnp.sin(angle), jnp.cos(angle)]]
    )
    tensor = jnp.eye(3).at[0, 0].set(n_o**2)
    tensor = tensor.at[1:, 1:].set(axes.T @ jnp.diag(jnp.array([n_o, n_e]) ** 2) @ axes)
    permittivity = jnp.tile(jnp.eye(3), (64, 1, 1, 1, 1))
    permittivity = permittivity.at[20 : 20 + num_slab].set(tensor)
    sample = add_absorbing_bc(Sample(permittivity, dx), axis=0, thickness=5.0)
    out = solve(sample, plane_wave((1, 1), dx, Y_POLARIZED), tol=1e-5)

    k0 = 2 * jnp.pi
    t = jnp.array([slab_transmission(n, num_slab * dx, k0) for n in (n_o, n_e)])
    expected = axes.T @ (t * (axes @ jnp.array([1.0, 0.0])))
    expected = expected * jnp.exp(1j * k0 * (63 - num_slab) * dx)
    assert relative_error(out.u[-1, 0, 0, 1:], expected) < 2e-2


@pytest.mark.parametrize(
    "polarization, anisotropic, tolerance, tolerance_outside_edge",
    [("x", False, 0.02, 0.02), ("y", True, 0.035, 0.0125)],
)
def test_cylinder_mie(polarization, anisotropic, tolerance, tolerance_outside_edge):
    # Relative error of the total complex field, both inside and outside a cylinder
    # with a diameter of 2 wavelengths, sampled with 16 pixels per wavelength.
    dx, radius, n_cylinder, shape = 1 / 16, 1.0, 1.5, (64, 64, 1)
    permittivity = round_object(shape, dx, radius, n_cylinder, anisotropic)
    sample = Sample(permittivity, dx)
    z, y = np.moveaxis(np.asarray(sample.grid)[:, :, 0, :2], -1, 0)
    amplitude = X_POLARIZED if polarization == "x" else Y_POLARIZED
    out = solve(
        add_absorbing_bc(sample, axis=(0, 1), thickness=3.0),
        plane_wave(shape[1:], dx, amplitude),
    )
    k0 = 2 * np.pi
    # The phase of our plane wave is zero at the first plane.
    expected = cylinder_mie(z, y, radius, n_cylinder, k0, polarization)
    expected = expected * np.exp(-1j * k0 * z[0, 0])
    u = np.asarray(out.u)[:, :, 0]
    assert relative_error(u, expected) < tolerance
    # The normal component of the field is discontinuous at the edge.
    away = np.abs(np.hypot(z, y) - radius) > 1.5 * dx
    assert relative_error(u[away], expected[away]) < tolerance_outside_edge


def test_sphere_mie_extinction():
    dx, radius, n_sphere, shape, k0 = 0.1, 0.5, 1.33, (16, 16, 16), 2 * np.pi
    permittivity = round_object(shape, dx, radius, n_sphere, oversampling=4)
    sample = add_absorbing_bc(Sample(permittivity, dx), axis=(0, 1, 2), thickness=2.0)
    out = solve(sample, plane_wave(shape[1:], dx, X_POLARIZED), tol=1e-3)
    # Optical theorem: extinction is the work done by the incident field.
    incident = np.exp(1j * k0 * dx * np.arange(shape[0]))[:, None, None]
    work = np.sum((permittivity - 1) * out.u[..., 2] * incident.conj()).imag
    extinction = k0 * work * dx**3 / (np.pi * radius**2)
    expected = sphere_extinction_efficiency(radius, n_sphere, k0)
    assert abs(extinction / expected - 1) < 0.03


def scatterer(shape=(24, 20, 1), dx=0.1, axis=(0, 1)):
    sample = EmptySample(shape, dx)
    disk = jnp.sum(sample.grid**2, axis=-1) < 0.5**2
    return add_absorbing_bc(
        sample.replace(permittivity=1.0 + 0.8 * disk), axis=axis, thickness=1.0
    )


def test_solvers_agree():
    sample, field = scatterer(), plane_wave((20, 1), 0.1, Y_POLARIZED)
    expected = solve(sample, field, tol=1e-5).u
    assert (
        relative_error(solve(sample, field, tol=1e-5, use_bicgstab=True).u, expected)
        < 1e-3
    )
    assert (
        relative_error(solve(sample, field, tol=1e-5, implicit_diff=False).u, expected)
        < 1e-3
    )
    tensor = sample.replace(
        permittivity=sample.permittivity[..., None, None] * jnp.eye(3)
    )
    assert relative_error(solve(tensor, field, tol=1e-5).u, expected) < 1e-3


def test_chromatic_field():
    spectrum = (jnp.array([1.0, 1.2]), jnp.array([1.0, 1.0]))
    field = plane_wave((20, 1), 0.1, X_POLARIZED, spectrum)
    out = solve(scatterer(), field)
    assert isinstance(out, ChromaticVectorField)
    assert_shape(out.u, (24, 20, 1, 2, 3))
    for idx, wavelength in enumerate(spectrum[0]):
        mono = solve(scatterer(), plane_wave((20, 1), 0.1, X_POLARIZED, wavelength))
        assert relative_error(out.u[..., idx, :], mono.u) < 1e-3


@pytest.mark.parametrize(
    "kwargs", [{}, {"use_bicgstab": True}, {"implicit_diff": False}]
)
@pytest.mark.parametrize("anisotropic", [False, True])
def test_gradients(kwargs, anisotropic):
    with jax.enable_x64(True):
        sample = EmptySample((16, 12, 1), 0.125)
        disk = jnp.sum(sample.grid**2, axis=-1) < 0.5**2
        weights = jnp.eye(3)
        if anisotropic:
            weights = weights + 0.2 * jnp.ones((3, 3))
            disk = disk[..., None, None] * weights
            sample = sample.replace(
                permittivity=jnp.tile(jnp.eye(3), (16, 12, 1, 1, 1))
            )
        absorbing = add_absorbing_bc(sample, axis=(0, 1), thickness=0.75)
        current_density = jnp.zeros((*absorbing.shape, 3)).at[8, 12, 0].set(1.0)
        source = Source(current_density, 2 * jnp.pi)

        def loss_fn(contrast):
            permittivity = sample.permittivity + contrast * disk
            padded = add_absorbing_bc(
                sample.replace(permittivity=permittivity), axis=(0, 1), thickness=0.75
            )
            E = solve(padded, source, tol=1e-9, maxiter=3000, **kwargs)
            return 1e10 * jnp.sum(jnp.abs(E[20, 10:14]) ** 2)

        gradient = jax.jit(jax.grad(loss_fn))(0.8)
        step = 1e-4
        expected = (loss_fn(0.8 + step) - loss_fn(0.8 - step)) / (2 * step)
        assert gradient != 0
        assert jnp.allclose(gradient, expected, rtol=1e-5)


def test_field_gradient_is_finite():
    # Also for a homogeneous sample, for which nothing is scattered.
    field = plane_wave((20, 1), 0.1, X_POLARIZED)

    def loss_fn(contrast):
        sample = scatterer()
        permittivity = sample.permittivity.at[sample.ROI].set(1.0 + contrast)
        out = solve(sample.replace(permittivity=permittivity), field)
        return jnp.sum(out.intensity[-1])

    gradient = jax.jit(jax.grad(loss_fn))(jnp.zeros((24, 20, 1)))
    assert jnp.all(jnp.isfinite(gradient)) and jnp.any(gradient != 0)


@pytest.mark.parametrize("anisotropic", [False, True])
def test_shift_and_scale(anisotropic):
    permittivity = scatterer().permittivity
    if anisotropic:
        tensor = jnp.diag(jnp.array([1.0, 1.2, 1.5])).at[0, 1].set(0.3)
        permittivity = permittivity[..., None, None] * tensor
        norm = lambda x: jnp.linalg.norm(x, ord=2, axis=(-2, -1))  # noqa: E731
        identity = jnp.eye(3)
    else:
        norm, identity = jnp.abs, 1.0
    shift, scale = get_shift_and_scale(permittivity)
    assert jnp.max(norm(permittivity - shift * identity)) < 1 / jnp.abs(scale)
    assert shift.imag >= 0
    # The optimal circle passes through at least two points at opposite sides.
    if not anisotropic:
        diameter = jnp.max(
            jnp.abs(permittivity.ravel()[:, None] - permittivity.ravel())
        )
        assert 1 / jnp.abs(scale) < 1.1 * 1.2 * diameter / 2


def test_add_absorbing_bc():
    sample = add_absorbing_bc(
        EmptySample((4, 6, 8), 0.5, 1.33), axis=(0, 2), thickness=1.0
    )
    assert sample.shape == (8, 6, 12)
    assert sample.permittivity[sample.ROI].shape == (4, 6, 8)
    assert jnp.allclose(sample.permittivity[sample.ROI], 1.33**2)
    assert jnp.allclose(sample.permittivity[0, 0, 0], (1.33 + 0.25j) ** 2)
    again = add_absorbing_bc(sample, axis=1, thickness=1.0)
    assert again.permittivity[again.ROI].shape == (4, 6, 8)
    tensor = Sample(jnp.tile(1.33**2 * jnp.eye(3), (4, 6, 8, 1, 1)), 0.5, 1.33)
    tensor = add_absorbing_bc(tensor, axis=(0, 2), thickness=1.0)
    assert jnp.allclose(
        tensor.permittivity, sample.permittivity[..., None, None] * jnp.eye(3)
    )


def test_invalid_input():
    sample = scatterer()
    with pytest.raises(ValueError, match="Permittivity must have shape"):
        Sample(jnp.ones((3, 4, 4, 4)), 0.1)
    with pytest.raises(TypeError, match="vectorial"):
        solve(sample, cf.plane_wave((20, 1), 0.1, 1.0))
    with pytest.raises(ValueError, match="region of interest"):
        solve(sample, plane_wave((20, 2), 0.1, X_POLARIZED))
    with pytest.raises(ValueError, match="does not match"):
        solve(sample, Source(jnp.zeros((3, 24, 20, 1)), 1.0))
    with pytest.raises(Exception, match="same sampling"):
        jax.block_until_ready(solve(sample, plane_wave((20, 1), 0.2, X_POLARIZED)))


@pytest.mark.parametrize("use_bicgstab", [False, True])
def test_not_converged(use_bicgstab):
    sample, field = scatterer(), plane_wave((20, 1), 0.1, X_POLARIZED)
    kwargs = {"maxiter": 2, "tol": 1e-6, "use_bicgstab": use_bicgstab}
    with pytest.raises(Exception):
        # The error is only raised when the result is ready on a GPU.
        jax.block_until_ready(solve(sample, field, **kwargs))
    out = solve(sample, field, throw=False, **kwargs)
    assert jnp.all(jnp.isfinite(out.u))
