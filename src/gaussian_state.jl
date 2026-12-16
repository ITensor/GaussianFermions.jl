import LinearAlgebra as la
using NamedArrays: NamedArray, dimnames, names

"""
GaussianState

Represents a Gaussian (free fermion) state. Orbital or mode labels can be plain integer
site labels (spinless fermions) or [`Up`](@ref)/[`Dn`](@ref) spin labels
(spinful fermions).

A state stores only the orbitals with nonzero occupancy, since the others do
not contribute to it. A pure state has every occupancy fₙ = 1: its orbitals are
exactly the occupied ones. A mixed state can have fractional occupancies
fₙ ∈ (0,1].

The orbitals and occupancies fix the state up to an overall scalar. For a pure
state the phase of that scalar is held by the orbitals, and its magnitude by
`logtrace`, the logarithm of the trace of the density matrix (``\\log⟨ψ|ψ⟩``
for a pure state |ψ⟩). Storing the logarithm keeps the norm representable under
imaginary-time evolution, where it grows or decays exponentially. See
[`trace`](@ref GaussianFermions.trace) and
[`logtrace`](@ref GaussianFermions.logtrace).

The single-particle density matrix or correlation matrix
for such a state is given by
C_ij = ∑ₙ ϕ̄_in f_n ϕ_jn
when the orbitals are orthonormal, as they are for every state the package
returns.

    GaussianState(orbitals::NamedArray, occupancy::Vector; logtrace = 0.0)

Construct a Gaussian state, normalized by default. Orbitals whose occupancy is
below [`default_tolerance`](@ref GaussianFermions.default_tolerance) are
dropped.
"""
struct GaussianState <: AbstractGaussianState
    orbitals::NamedArray
    occupancy::Vector
    logtrace::Float64
    function GaussianState(orbitals::NamedArray, occupancy::Vector; logtrace::Real = 0.0)
        keep = findall(≥(default_tolerance()), occupancy)
        if length(keep) < length(occupancy)
            orbitals = orbitals[:, keep]
            occupancy = occupancy[keep]
        end
        return new(orbitals, occupancy, logtrace)
    end
end

"""
    orbitals(ϕ::GaussianState)

Return the single-particle orbital matrix of the state `ϕ` as a `NamedArray`.
Rows are labeled by "orbital labels" or "mode labels" and columns by integers.
Only orbitals with nonzero occupancy are stored, so for a pure state with ``N``
fermions on ``L`` modes the matrix is ``L \\times N``.
"""
orbitals(ϕ::GaussianState) = ϕ.orbitals

"""
    occupancy(ϕ::GaussianState)

Return the occupancy vector of `ϕ`. Each entry `fₙ` gives the occupation of
orbital `n`: `fₙ = 1` for a pure state, or `fₙ ∈ (0,1]` for a mixed state.
"""
occupancy(ϕ::GaussianState) = ϕ.occupancy

"""
    logtrace(ϕ::GaussianState)

Return the logarithm of the trace of the density matrix of the Gaussian state.
For a pure Gaussian state |ψ⟩ this is ``\\log⟨ψ|ψ⟩``. It is `-Inf` for the
zero state.
"""
logtrace(ϕ::GaussianState) = ϕ.logtrace

"""
    trace(ϕ::GaussianState)

Return the trace of the density matrix of the Gaussian state. For a pure
Gaussian state |ψ⟩ this is ⟨ψ|ψ⟩. It is computed as `exp(logtrace(ϕ))`, so it
can overflow or underflow where [`logtrace`](@ref GaussianFermions.logtrace)
does not.
"""
trace(ϕ::GaussianState) = exp(logtrace(ϕ))

"""
    norm(ϕ::GaussianState)

For a pure Gaussian state |ψ⟩ returns the norm √⟨ψ|ψ⟩.
"""
la.norm(ϕ::GaussianState) = exp(logtrace(ϕ) / 2)

Base.length(ϕ::GaussianState) = size(orbitals(ϕ), 1)

function Base.copy(ϕ::GaussianState)
    return GaussianState(orbitals(ϕ), occupancy(ϕ); logtrace = logtrace(ϕ))
end

"""
    normalize(ϕ::GaussianState)

Return a Gaussian state equivalent to ϕ but with unit norm i.e. a trace of 1.
"""
normalize(ϕ::GaussianState) = GaussianState(orbitals(ϕ), occupancy(ϕ))

# Wrap an orbital matrix with the row and column names of the orbitals of ϕ
function named_orbitals(ϕ::GaussianState, Φ::AbstractMatrix)
    return NamedArray(Φ, Tuple(names(orbitals(ϕ))), Tuple(dimnames(orbitals(ϕ))))
end

"""
    labels(ϕ::GaussianState)

Return the orbital or mode labels of the state `ϕ`.
"""
labels(ϕ::GaussianState) = names(orbitals(ϕ), 1)

"""
    ispure(ϕ::GaussianState)

Return `true` if `ϕ` is a pure Gaussian state, i.e. all of its occupancies are
1 to within [`default_tolerance`](@ref GaussianFermions.default_tolerance).
Orbitals with occupancy 0 are never stored.
"""
ispure(ϕ::GaussianState) = all(>(1 - default_tolerance()), occupancy(ϕ))

"""
    has_spin(ϕ::GaussianState)

Return `true` if the orbital labels of `ϕ` are spin labels ([`Up`](@ref) or [`Dn`](@ref)).
"""
has_spin(ϕ::GaussianState) = first(names(ϕ.orbitals, 1)) isa Spin

"""
    *(a::Number, ϕ::GaussianState)

Multiply the pure state `ϕ` by the scalar `a`. The trace is multiplied by
``|a|^2`` and the phase of `a` is absorbed into the first orbital.
Throws an error for mixed states, and for a vacuum state (which has no orbital
to hold the phase) when `a` is not real and positive.
"""
function Base.:*(a::Number, ϕ::GaussianState)
    ispure(ϕ) || error("Scalar multiplication is only defined for pure GaussianStates")
    phase = iszero(a) ? one(a) : sign(a)
    orbs = orbitals(ϕ)
    if !isone(phase)
        size(orbs, 2) == 0 &&
            error("Cannot multiply the vacuum state by a non-positive scalar")
        Φ = Matrix(orbs) .* one(phase)
        Φ[:, 1] .*= phase
        orbs = named_orbitals(ϕ, Φ)
    end
    return GaussianState(orbs, occupancy(ϕ); logtrace = logtrace(ϕ) + 2 * log(abs(a)))
end
Base.:*(ϕ::GaussianState, a::Number) = a * ϕ

"""
    check_orthonormal(ϕ::GaussianState; atol = 1.0e-10)

Throw an error unless the orbitals of `ϕ` are orthonormal, i.e. ``Φ^† Φ = I``
to within `atol` in every entry.
"""
function check_orthonormal(ϕ::GaussianState; atol = 1.0e-10)
    Φ = Matrix(orbitals(ϕ))
    err = maximum(abs, Φ' * Φ - la.I; init = 0.0)
    if err > atol
        error(
            "Orbitals of GaussianState are not orthonormal: " *
                "max |Φ†Φ - I| = $err exceeds atol = $atol"
        )
    end
    return nothing
end

"""
    orthonormalize(ϕ::GaussianState)

Return a state equal to the pure state `ϕ`, whose orbitals are orthonormal.

The orbitals ``Φ`` are replaced by ``Q`` from the QR decomposition
``Φ = Q R`` with the diagonal of ``R`` made positive. This makes the result
unique and keeps the phase of the many-body state, whose amplitude changes by
the factor ``\\det R > 0``. That factor is moved into the trace: `logtrace`
increases by ``2 \\sum_i \\log R_{ii}``.
"""
function orthonormalize(ϕ::GaussianState)
    ispure(ϕ) || error("orthonormalize is only defined for pure states")
    Q, R_diag = positive_qr(Matrix(orbitals(ϕ)))
    log_det_R = sum(log, R_diag; init = 0.0)
    return GaussianState(
        named_orbitals(ϕ, Q), occupancy(ϕ); logtrace = logtrace(ϕ) + 2 * log_det_R
    )
end

# Thin QR decomposition Φ = Q R with the diagonal of R made positive.
# Returns Q and the diagonal of R.
function positive_qr(Φ::AbstractMatrix)
    F = la.qr(Φ)
    R_diag = la.diag(F.R)
    phases = map(r -> iszero(r) ? one(r) : sign(r), R_diag)
    return Matrix(F.Q) * la.Diagonal(phases), abs.(R_diag)
end
