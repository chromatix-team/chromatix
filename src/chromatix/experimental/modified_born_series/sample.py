from typing import Self

import equinox as eqx
import jax.numpy as jnp
import scipy.constants as const
from jaxtyping import Array, ArrayLike, Complex, Float, Num, ScalarLike

from chromatix.core.base import replace

__all__ = ["Sample", "EmptySample", "Source", "add_absorbing_bc"]


class Sample(eqx.Module):
    """
    A 3D distribution of (relative) permittivity, sampled on a uniform grid.

    All arrays follow the ``(z y x)`` order used throughout Chromatix, both for
    the spatial axes and for the components of vectors and tensors.

    Attributes:
        permittivity: The relative permittivity. Either of shape ``(z y x)`` for
            an isotropic material, or of shape ``(z y x 3 3)`` for an anisotropic
            material, where the last two axes hold the permittivity tensor in
            ``(z y x)`` order. A positive imaginary part means absorption.
        spacing: The sample spacing in units of distance, equal for all axes.
        n_background: The refractive index of the homogeneous medium in which
            the sample is embedded.
        ROI: The region of interest, i.e. the part of the volume which is not an
            absorbing boundary. Set by ``add_absorbing_bc``.
    """

    permittivity: Num[Array, "z y x"] | Num[Array, "z y x 3 3"]
    spacing: ScalarLike
    n_background: ScalarLike
    ROI: tuple[slice, slice, slice]

    def __init__(
        self,
        permittivity: Num[Array, "z y x"] | Num[Array, "z y x 3 3"],
        spacing: ScalarLike,
        n_background: ScalarLike = 1.0,
    ):
        permittivity = jnp.asarray(permittivity)
        is_tensor = permittivity.ndim == 5 and permittivity.shape[-2:] == (3, 3)
        if permittivity.ndim != 3 and not is_tensor:
            raise ValueError(
                "Permittivity must have shape (z y x) or (z y x 3 3), "
                f"got {permittivity.shape}."
            )
        self.permittivity = permittivity
        self.spacing = spacing
        self.n_background = n_background
        self.ROI = tuple(slice(0, size) for size in self.shape)

    @property
    def shape(self) -> tuple[int, int, int]:
        """The spatial shape ``(z y x)`` of the sample."""
        return self.permittivity.shape[:3]

    @property
    def is_anisotropic(self) -> bool:
        """Whether the permittivity is a tensor at every position."""
        return self.permittivity.ndim == 5

    @property
    def grid(self) -> Float[Array, "z y x 3"]:
        """
        The coordinates of the samples, with ``(z y x)`` along the last axis.
        This has the same origin as the grid of a ``Field`` for the y and x
        axes, except that the coordinate of a singleton axis is 0.
        """
        axes = [jnp.arange(N) - (N / 2 if N != 1 else 0) for N in self.shape]
        return self.spacing * jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)

    @property
    def k_grid(self) -> Float[Array, "z y x 3"]:
        """
        The angular frequencies, with ``(z y x)`` along the last axis. The zero
        frequency is at the first index, so this is not shifted to the center.
        """
        axes = [jnp.fft.fftfreq(N) for N in self.shape]
        grid = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)
        return 2 * jnp.pi * grid / self.spacing

    @property
    def extent(self) -> Float[Array, "3"]:
        """The lengths of the sample along ``(z y x)`` in units of distance."""
        return jnp.asarray(self.shape) * self.spacing

    def replace(self, **kwargs) -> Self:
        """Returns a copy of the sample with the given attributes replaced."""
        return replace(self, **kwargs)


def EmptySample(
    shape: tuple[int, int, int], spacing: ScalarLike, n_background: ScalarLike = 1.0
) -> Sample:
    """Creates a ``Sample`` of shape ``(z y x)`` filled with the background."""
    return Sample(jnp.full(tuple(shape), n_background**2), spacing, n_background)


class Source(eqx.Module):
    """
    A monochromatic current density distribution.

    Attributes:
        k0: The vacuum wavenumber.
        field: The source term ``-1j / k0 * c * mu_0 * current_density``. The
            last axis holds the ``(z y x)`` components.
    """

    k0: ScalarLike
    field: Complex[Array, "z y x 3"]

    def __init__(self, current_density: Num[Array, "z y x 3"], k0: ScalarLike):
        self.k0 = k0
        self.field = -1j / k0 * 1e-6 * const.c * const.mu_0 * current_density

    @property
    def current_density(self) -> Complex[Array, "z y x 3"]:
        return self.field / (-1j / self.k0 * 1e-6 * const.c * const.mu_0)


def _add_isotropic(permittivity: Array, isotropic: ArrayLike) -> Array:
    """Adds an isotropic permittivity to a scalar or tensorial permittivity."""
    if permittivity.ndim == 5:
        return permittivity + jnp.asarray(isotropic)[..., None, None] * jnp.eye(3)
    return permittivity + isotropic


def add_absorbing_bc(
    sample: Sample,
    axis: int | tuple[int, ...],
    thickness: float,
    max_extinction: float = 0.25,
    n_background: ScalarLike | None = None,
) -> Sample:
    """
    Pads the sample with absorbing layers, in which the extinction coefficient
    increases linearly. Without these the simulation is periodic.

    Args:
        sample: The sample to pad.
        axis: The axes to pad on both sides, where 0, 1, and 2 are z, y, and x.
        thickness: The thickness of each layer in units of distance.
        max_extinction: The extinction coefficient at the edge of the volume.
        n_background: The refractive index of the layers. Defaults to the
            background refractive index of the sample.

    Returns:
        The padded ``Sample``, in which ``ROI`` selects the original volume.
    """
    axis = axis if isinstance(axis, tuple) else (axis,)
    n_background = sample.n_background if n_background is None else n_background
    boundary_width = int(thickness / sample.spacing)
    widths = [boundary_width if idx in axis else 0 for idx in range(3)]
    pad_width = [(width, width) for width in widths]
    roi = tuple(
        slice(width + region.start, width + region.stop)
        for width, region in zip(widths, sample.ROI)
    )

    extinction = jnp.pad(
        jnp.zeros(sample.shape),
        pad_width,
        mode="linear_ramp",
        end_values=max_extinction,
    )
    absorption = (n_background + 1j * extinction) ** 2 - n_background**2

    # Pad the difference with the background, so that this works for tensors too.
    contrast = _add_isotropic(
        sample.permittivity, -jnp.full(sample.shape, n_background**2)
    )
    tensor_axes = [(0, 0)] * (contrast.ndim - 3)
    contrast = jnp.pad(contrast, pad_width + tensor_axes)
    permittivity = _add_isotropic(contrast, n_background**2 + absorption)
    return sample.replace(permittivity=permittivity, ROI=roi)
