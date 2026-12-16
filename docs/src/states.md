# States

## Type

```@docs
GaussianFermions.GaussianState
```

## Constructing States

```@docs
GaussianFermions.ground_state
```

## Accessors

```@docs
GaussianFermions.orbitals
GaussianFermions.occupancy
GaussianFermions.nparticles
GaussianFermions.labels(::GaussianFermions.GaussianState)
GaussianFermions.ispure
GaussianFermions.has_spin
```

## Norm

```@docs
GaussianFermions.trace
GaussianFermions.logtrace
GaussianFermions.norm(::GaussianFermions.GaussianState)
GaussianFermions.normalize
Base.:*(::Number, ::GaussianFermions.GaussianState)
```

## Orthonormality

```@docs
GaussianFermions.orthonormalize
GaussianFermions.check_orthonormal
```

## Tolerance

```@docs
GaussianFermions.default_tolerance
```
