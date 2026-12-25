from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg as spa
import optimistix as optx
from jaxtyping import Array, Complex, Num, ScalarLike

from chromatix import ChromaticVectorField, Field, VectorField
from chromatix.experimental.modified_born_series.incident import (
    incident_field,
    scattering_source,
)
from chromatix.experimental.modified_born_series.sample import Sample, Source
from chromatix.utils import matvec

__all__ = ["solve", "precondition", "get_shift_and_scale"]

# The preconditioned iteration converges when the scaled potential is < 1.
_SCALE_MARGIN = 1.1
# Avoids an infinite scale for (almost) homogeneous samples.
_MIN_RELATIVE_RADIUS = 1e-3
_NUM_DIRECTIONS = 64
_NUM_CENTER_STEPS = 256


def _enclosing_center(values: Num[Array, "..."]) -> Complex[Array, ""]:
    """
    Approximates the center of the smallest circle in the complex plane which
    encloses all ``values``, using the algorithm of Badoiu and Clarkson.
    """
    values = values.ravel()
    # Only the extreme points matter, so we first select those.
    angles = 2 * jnp.pi * jnp.arange(_NUM_DIRECTIONS) / _NUM_DIRECTIONS
    points = jax.lax.map(
        lambda angle: values[jnp.argmax((values * jnp.exp(-1j * angle)).real)], angles
    ).astype(jnp.result_type(values, jnp.complex64))

    def step(idx: int, center: Array) -> Array:
        farthest = points[jnp.argmax(jnp.abs(points - center))]
        return center + (farthest - center) / (idx + 2)

    return jax.lax.fori_loop(0, _NUM_CENTER_STEPS, step, points[0])


def _potential_norm(potential: Num[Array, "z y x *tensor"]) -> Num[Array, "z y x"]:
    """
    An upper bound for the spectral norm at every position. This is exact for
    scalar and diagonal potentials.
    """
    magnitude = jnp.abs(potential)
    if potential.ndim == 3:
        return magnitude
    max_row = jnp.max(jnp.sum(magnitude, axis=-1), axis=-1)
    max_column = jnp.max(jnp.sum(magnitude, axis=-2), axis=-1)
    return jnp.sqrt(max_row * max_column)


def get_shift_and_scale(
    permittivity: Num[Array, "z y x"] | Num[Array, "z y x 3 3"],
) -> tuple[Complex[Array, ""], Complex[Array, ""]]:
    """
    Determine an appropriate shift and scale, so that:

        * max |permittivity - shift| is small,

        * max |permittivity - shift| < 1 / |scale|, and

        * scale * forward is accretive (non-symmetric positive definite).

    The convergence rate is approximately proportional to |scale|, so the shift
    is chosen as the center of the smallest circle enclosing all permittivities.

    Args:
        permittivity: The relative permittivity of the material, with shape ``(z
            y x)`` or ``(z y x 3 3)``.

    Returns:
        The complex tuple ``(shift, scale)``.
    """
    is_tensor = permittivity.ndim == 5
    diagonal = (
        jnp.diagonal(permittivity, axis1=-2, axis2=-1) if is_tensor else permittivity
    )
    shift = _enclosing_center(diagonal)
    potential = permittivity - (shift * jnp.eye(3) if is_tensor else shift)
    radius = jnp.max(_potential_norm(potential))
    radius = jnp.maximum(radius, _MIN_RELATIVE_RADIUS * jnp.abs(shift))
    return shift, 1 / (_SCALE_MARGIN * 1j * radius)


def precondition(
    sample: Sample, source: Source
) -> tuple[Callable[[Array], Array], Complex[Array, "z y x 3"], Array]:
    """
    Preconditions the electromagnetic problem.

    Args:
        sample: The permittivity distribution and its sampling.
        source: The current density distribution and vacuum wavenumber.

    Returns:
        The tuple ``(prec_forward, prec_y, norm)`` with:

        1. A function to compute the preconditioned forward problem for an
            electric field distribution,

        2. The preconditioned right hand side with unit norm, and

        3. The norm by which the right hand side was divided.
    """
    # Normalise the grid on k0
    k_grid = sample.k_grid / source.k0
    k_sq = jnp.sum(k_grid**2, axis=-1, keepdims=True)
    k_sq_safe = jnp.where(k_sq == 0, 1.0, k_sq)

    # Result should be independent of preconditioner, so we don't calculate the grads.
    bias, scale = get_shift_and_scale(jax.lax.stop_gradient(sample.permittivity))
    k_bias_sq = bias * scale + 1

    def shifted_discrepancy(x: Array) -> Array:
        """The discrepancy after approximation of the scaled (an)isotropic problem, shifted by -1."""
        if sample.is_anisotropic:
            return scale * matvec(sample.permittivity, x) - k_bias_sq * x
        return x * (scale * sample.permittivity[..., None] - k_bias_sq)

    def split_trans_long_ft(y_ft: Array) -> tuple[Array, Array]:
        """Split a k-space vector field into its transverse and longitudinal components."""
        projection_coefficient = jnp.sum(k_grid * y_ft, axis=-1, keepdims=True)
        y_long_ft = k_grid / k_sq_safe * projection_coefficient
        return y_ft - y_long_ft, y_long_ft

    def shifted_approx_inv(y: Array) -> Array:
        """The inverse of the scaled and shifted-by-1 approximation to the scaled forward problem."""
        y_ft = jnp.fft.fftn(y, axes=(0, 1, 2))
        y_trans_ft, y_long_ft = split_trans_long_ft(y_ft)
        y_inv = y_trans_ft / (k_bias_sq - scale * k_sq) + y_long_ft / k_bias_sq
        return jnp.fft.ifftn(y_inv, axes=(0, 1, 2))

    def prec_forward(x: Array) -> Array:
        """The preconditioned problem does not actually require execution of the forward problem."""
        return -shifted_discrepancy(shifted_approx_inv(shifted_discrepancy(x)) + x)

    prec_y = -shifted_discrepancy(shifted_approx_inv(source.field * scale))
    # A unit norm avoids underflow and makes the tolerance relative. This does
    # not change the solution either, so we don't calculate the grads.
    norm = jnp.linalg.norm(jax.lax.stop_gradient(prec_y))
    norm = jnp.where(norm == 0, 1.0, norm)
    return prec_forward, prec_y / norm, norm


def _solve_currents(
    sample: Sample,
    source: Source,
    initial_E: Array | None,
    maxiter: int,
    tol: float,
    implicit_diff: bool,
    use_bicgstab: bool,
    throw: bool,
) -> Complex[Array, "z y x 3"]:
    """Solves for the electric field which is radiated by a current density."""
    if source.field.shape != (*sample.shape, 3):
        raise ValueError(
            f"Source of shape {source.field.shape} does not match a sample of shape "
            f"{sample.shape}: expected {(*sample.shape, 3)}."
        )
    prec_forward, prec_y, norm = precondition(sample, source)
    x0 = prec_y if initial_E is None else (initial_E / norm).astype(prec_y.dtype)

    def fixed_point(
        matvec_fn: Callable, y: Array, x: Array, adjoint: optx.AbstractAdjoint
    ) -> Array:
        # NOTE: The adjoint problem has a right hand side with any norm.
        y_norm = jnp.linalg.norm(jax.lax.stop_gradient(y))

        # NOTE: Optimistix does not fully support complex numbers, so we split them.
        def step(state: tuple[Array, Array], _: None) -> tuple[Array, Array]:
            x = jax.lax.complex(*state)
            x = y - matvec_fn(x) + x
            return x.real, x.imag

        solution = optx.fixed_point(
            step,
            optx.FixedPointIteration(
                rtol=0.0,
                atol=tol * jnp.where(y_norm == 0, 1.0, y_norm),
                norm=optx.two_norm,
            ),
            (x.real, x.imag),
            max_steps=maxiter,
            adjoint=adjoint,
            throw=throw,
        )
        return jax.lax.complex(*solution.value)

    if use_bicgstab:
        x, _ = spa.bicgstab(prec_forward, prec_y, x0, maxiter=maxiter, tol=tol)
        if throw:
            # The recursive residual of BiCGStab drifts away from the true one.
            residual = jnp.linalg.norm(prec_y - prec_forward(x))
            x = eqx.error_if(
                x,
                ~(residual <= 10 * tol),
                "BiCGStab did not converge: increase `maxiter` or `tol`.",
            )
    elif implicit_diff:
        # The problem is linear and its transpose is accretive as well, so the same
        # iteration solves for the derivatives.
        adjoint = optx.ImplicitAdjoint()
        x0 = jax.lax.stop_gradient(x0)
        x = jax.lax.custom_linear_solve(
            prec_forward,
            prec_y,
            solve=lambda A, y: fixed_point(A, y, x0, adjoint),
            transpose_solve=lambda A, y: fixed_point(A, y, y, adjoint),
        )
    else:
        x = fixed_point(prec_forward, prec_y, x0, optx.RecursiveCheckpointAdjoint())

    return x * norm


def solve(
    sample: Sample,
    source: Source | VectorField | ChromaticVectorField,
    initial_E: Array | None = None,
    maxiter: int = 1000,
    tol: float = 1e-4,
    implicit_diff: bool = True,
    use_bicgstab: bool = False,
    throw: bool = True,
    pad_width: int | tuple[int, int] = 0,
) -> Complex[Array, "z y x 3"] | VectorField | ChromaticVectorField:
    """
    Solve Maxwell's equations for the electric field with the modified Born
    series [1, 2, 3].

    The source is either a current density or an incident ``Field``. An incident
    ``Field`` is located at the first z plane of the region of interest of the
    sample and travels in the positive z direction. In that case we only solve
    for the scattered field, so the incident field is not affected by the
    absorbing boundaries. The sampling of the ``Field`` should match that of the
    region of interest.

    [1]: Osnabrugge et al., https://doi.org/10.1016/j.jcp.2016.06.034
    [2]: Krüger et al., https://doi.org/10.1364/OE.25.025165
    [3]: Vettenburg et al., https://doi.org/10.1364/OE.27.011946

    Args:
        sample: The permittivity distribution and its sampling.
        source: Either a ``Source``, or a vectorial ``Field`` without batch
            dimensions. The z component of a ``Field`` is ignored and follows from
            the other components.
        initial_E: An optional starting point for the solver. This is the
            scattered field if ``source`` is a ``Field``.
        maxiter: The maximum number of iterations.
        tol: The tolerance on the norm of the residual of the preconditioned
            problem, relative to the norm of its right hand side.
        implicit_diff: Whether to calculate gradients by solving the adjoint
            problem, instead of differentiating through all iterations. Only
            used by the fixed-point iteration. Defaults to ``True``.
        use_bicgstab: By default (``False``), the memory-efficient fixed-point
            iteration is used. When set to ``True``, the faster-converging
            stabilized bi-conjugate-gradient algorithm (BiCGStab) is used.
        throw: Whether to raise an error if the solver did not converge. When set
            to ``False``, the last iterate is returned.
        pad_width: The number of pixels to pad with zeros in y and x when an
            incident ``Field`` is propagated through the background. Defaults to
            0, so that a plane wave has an infinite extent.

    Returns:
        If ``source`` is a ``Source``, the electric field in the full volume as
        an array of shape ``(z y x 3)``. If ``source`` is a ``Field``, the total
        electric field in the region of interest as a ``Field`` of the same type,
        with z as batch dimension.
    """

    def solve_currents(source: Source) -> Array:
        return _solve_currents(
            sample, source, initial_E, maxiter, tol, implicit_diff, use_bicgstab, throw
        )

    if not isinstance(source, Field):
        return solve_currents(source)

    incident = incident_field(sample, source, pad_width)

    def solve_scattered(E_incident: Array, k0: ScalarLike) -> Array:
        scattered = solve_currents(scattering_source(sample, E_incident, k0))
        return scattered[sample.ROI]

    if isinstance(source, VectorField):
        scattered = solve_scattered(incident.u, source.k.squeeze())
    else:
        scattered = jax.vmap(solve_scattered, in_axes=(-2, 0), out_axes=-2)(
            incident.u, source.k
        )
    return incident + scattered
