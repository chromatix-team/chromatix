import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Complex, ScalarLike

from chromatix import ChromaticVectorField, Field, VectorField, crop, pad
from chromatix.experimental.modified_born_series.sample import (
    Sample,
    Source,
    _add_isotropic,
)
from chromatix.utils import matvec

__all__ = ["incident_field", "scattering_source"]

# Waves with a smaller normalized kz do not propagate along z.
_MIN_KZ = 1e-3


def _check_field(sample: Sample, field: Field) -> Field:
    """Checks that ``field`` can illuminate the region of interest of ``sample``."""
    if not isinstance(field, (VectorField, ChromaticVectorField)):
        raise TypeError(
            "The modified Born series requires a vectorial Field, "
            f"got {type(field).__name__}. Create one with `scalar=False`."
        )
    if field.num_batch_dims != 0:
        raise ValueError(
            f"Field should not have batch dimensions, got shape {field.shape}. "
            "Use `jax.vmap` instead."
        )
    roi_shape = tuple(region.stop - region.start for region in sample.ROI[1:])
    if field.spatial_shape != roi_shape:
        raise ValueError(
            f"Field of shape {field.spatial_shape} does not match the region of "
            f"interest of the sample, which has shape {roi_shape}."
        )
    u = eqx.error_if(
        field.u,
        jnp.any(jnp.abs(field.dx - sample.spacing) > 1e-5 * sample.spacing),
        "Incoming field must have same sampling as sample.",
    )
    return field.replace(u=u)


def incident_field(
    sample: Sample,
    field: VectorField | ChromaticVectorField,
    pad_width: int | tuple[int, int] = 0,
) -> VectorField | ChromaticVectorField:
    """
    Propagates ``field`` through the homogeneous background of ``sample`` with
    the vectorial angular spectrum method.

    Args:
        sample: The sample which defines the background and the z planes.
        field: The field at the first z plane of the region of interest. Its z
            component is ignored, and calculated such that the field is
            divergence-free.
        pad_width: The number of pixels to pad with zeros in y and x.

    Returns:
        The field at all z planes in the region of interest, with z as batch
        dimension.
    """
    field = pad(_check_field(sample, field), pad_width)
    axes = field.spatial_dims
    num_planes = sample.ROI[0].stop - sample.ROI[0].start

    # Everything is normalised on the vacuum wavenumber. The shape of the k grid is
    # (y x 1 d) for a VectorField and (y x wv 1 d) for a ChromaticVectorField.
    k0 = field.k if isinstance(field, ChromaticVectorField) else field.k.squeeze()
    k_yx = jnp.fft.ifftshift(field.k_grid.squeeze(-2), axes=(0, 1)) / k0[..., None]
    kz = jnp.sqrt(sample.n_background**2 - jnp.sum(k_yx**2, axis=-1) + 0j)[..., None]
    is_valid = jnp.abs(kz) > _MIN_KZ
    kz_safe = jnp.where(is_valid, kz, 1.0)

    u_yx = jnp.fft.fftn(field.u[..., 1:], axes=axes)
    u_z = -jnp.sum(k_yx * u_yx, axis=-1, keepdims=True) / kz_safe
    u_ft = jnp.where(is_valid, jnp.concatenate([u_z, u_yx], axis=-1), 0.0)

    z = sample.spacing * jnp.arange(num_planes).reshape(-1, *([1] * field.ndim))
    u = jnp.fft.ifftn(u_ft * jnp.exp(1j * k0[..., None] * kz * z), axes=axes)
    return crop(field.replace(u=u), pad_width)


def scattering_source(
    sample: Sample, E_incident: Complex[Array, "z y x 3"], k0: ScalarLike
) -> Source:
    """
    Calculates the source of the scattered field, for a given incident field in
    the region of interest.
    """
    contrast = _add_isotropic(
        sample.permittivity[sample.ROI], -jnp.asarray(sample.n_background**2)
    )
    if sample.is_anisotropic:
        polarization = matvec(contrast, E_incident)
    else:
        polarization = contrast[..., None] * E_incident
    field = jnp.zeros((*sample.shape, 3), dtype=polarization.dtype)
    source = Source(field, k0)
    return eqx.tree_at(
        lambda s: s.field, source, field.at[sample.ROI].set(-polarization)
    )
