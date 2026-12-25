# The modified Born series in JAX

This is Chromatix' experimental implementation of the modified Born series (MBS), originally implemented in collaboration with Tom Vettenburg of macromax. It solves Maxwell's equations for an arbitrary distribution of the permittivity, including reflections and multiple scattering, and it is differentiable.

```python
import jax.numpy as jnp

import chromatix.functional as cf
from chromatix.experimental.modified_born_series import Sample, add_absorbing_bc, solve

permittivity = jnp.ones((64, 32, 32)).at[24:40, 8:24, 8:24].set(1.5**2)  # z y x
sample = add_absorbing_bc(Sample(permittivity, spacing=0.05), axis=(0, 1, 2), thickness=1.0)
field = cf.plane_wave(
    (32, 32), 0.05, 0.5, amplitude=cf.linear(0.0), power=None, scalar=False
)
out = solve(sample, field)  # VectorField of shape (64 32 32 3)
```

There are two examples in the `docs/examples` folder: `modified_born.ipynb` shows the basics, and `modified_born_inverse_design.ipynb` designs a lens. `examples/modified_born_benchmark.py` measures the speed.

## Conventions

- All arrays have the order `(z y x)`, for both the axes and the components of vectors and tensors. The permittivity has shape `(z y x)`, or `(z y x 3 3)` for anisotropic materials.
- The time dependence is `exp(-1j * omega * t)`, so absorption is a positive imaginary part of the permittivity.
- A `Field` source is located at the first z plane of the sample without its absorbing boundaries, and travels in the positive z direction. The result is the total field at all z planes, with z as batch dimension. The z component of the source is calculated from the y and x components.
- For any other source use `Source`, which takes a current density. In this case the result is an array for the full volume.
- Without absorbing boundaries the simulation is periodic. A plane wave always has an infinite extent, as the boundaries only act on the scattered field.

## Convergence and accuracy

- The number of iterations increases with the size of the sample and with the range of the permittivity. Resonant structures converge slowly. `use_bicgstab=True` usually needs fewer iterations, but more memory.
- `tol` is the norm of the residual relative to that of the preconditioned source. The error of the field can be (much) larger, especially for resonant structures.
- `solve` raises an error if it does not converge within `maxiter` iterations. Use `throw=False` to get the last iterate instead.
- Average the permittivity over each voxel at the edges of an object instead of using a binary mask, which reduces the error several times. Use a tensor (the harmonic average along the normal of the surface, the arithmetic average in the other directions) if the electric field has a component normal to the surface.

The tests compare the MBS with Mie theory. The relative error of the complex field for a cylinder with a diameter of 2 wavelengths and a refractive index of 1.5, sampled with 16 pixels per wavelength, is:

| Polarization | Permittivity at the edge | Error | Error, > 1.5 pixels from the edge |
|---|---|---|---|
| Along the cylinder | average | 1.4% | 1.4% |
| Perpendicular | average | 5.4% | 4.1% |
| Perpendicular | tensor | 2.9% | 1.0% |

## Benchmark

`examples/modified_born_benchmark.py` simulates a polystyrene sphere in water with a wavelength of 0.532 um, a spacing of 0.05 um, and absorbing boundaries of 1.5 um. The gradient is with respect to all voxels, and includes the forward solve. The error is that of the extinction efficiency compared to Mie theory. On an NVIDIA RTX 3090:

| Voxels (with boundary) | Diameter (um) | Solver | Solve (s) | Gradient (s) | Extinction | Mie | Error |
|---|---|---|---|---|---|---|---|
| 64^3 (124^3) | 2.56 | fixed-point | 0.321 | 0.553 | 1.7210 | 1.7001 | +1.23% |
| 64^3 (124^3) | 2.56 | BiCGStab | 0.139 | 0.285 | 1.7209 | 1.7001 | +1.22% |
| 128^3 (188^3) | 5.12 | fixed-point | 3.037 | 5.161 | 2.2803 | 2.2414 | +1.73% |
| 128^3 (188^3) | 5.12 | BiCGStab | 1.676 | 3.300 | 2.2806 | 2.2414 | +1.75% |
| 192^3 (252^3) | 7.68 | fixed-point | 19.924 | 35.835 | 2.3990 | 2.3809 | +0.76% |
| 192^3 (252^3) | 7.68 | BiCGStab | 6.077 | 12.456 | 2.3991 | 2.3809 | +0.77% |
| 256^3 (316^3) | 10.24 | fixed-point | 293.547 | 488.076 | 2.1499 | 2.1251 | +1.17% |

We did not measure BiCGStab for the largest sample. The size with boundaries, 316 = 4 x 79, has a large prime factor, which generally makes FFTs slower. Prefer sizes with only small prime factors.

The remaining error is caused by the boundaries and not by the sampling: for the smallest sphere it decreases from 1.2% to 0.17% with boundaries of 3 um, while it stays at 1.2% with a spacing of 0.025 um. With both boundaries of 3 um and a spacing of 0.033 um it is 0.08%.

## Changes with respect to the first version

These changes break existing code:

- The order of all axes and vector components changed from `(x y z)` to `(z y x)`. To convert old arrays, use `permittivity.transpose(2, 1, 0)` and `current_density.transpose(2, 1, 0, 3)[..., ::-1]`.
- The coordinates in `Sample.grid` follow those of `Field`, which is a shift of half a pixel for axes with an odd size.
- `EmptySample` is filled with the background instead of zeros.
- `tol` is relative instead of absolute, and `solve` raises an error without convergence.
- `precondition` returns the norm of the right hand side as third value instead of its maximum.

## TODO

- [x] Change x-y-z ordering to z-y-x, inline with Chromatix.
- [x] Add tensorial permittivities
- [x] Add example on inverse design
- [x] Take Chromatix `Field` as source, and return `Field`.
- [x] Change Jaxopt optimiser to Optimistix
- [ ] Add Chiral and magnetic terms.
