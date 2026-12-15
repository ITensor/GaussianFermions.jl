import GaussianFermions as gf
using LinearAlgebra: Diagonal, det
using Printf: @printf
using Test

include("utilities/hamiltonians.jl")
include("utilities/write_data.jl")

@testset "Spinless Fermion Dynamics" begin
    N = 10
    H1 = fermion_chain_h(N)
    Nf = N ÷ 2
    c = N ÷ 2  # center site
    E0, ϕ0 = gf.ground_state(H1; Nf = Nf - 1)

    # H2 is a perturbation on H1
    H2 = gf.GaussianOperator(N)
    H2 = gf.add_hop(H2, c, c + 1, -1)

    H = H1 + H2

    # Evaluate density at site c using Schrodinger picture
    densities = Float64[]
    dt = 0.02
    T = 100.0
    time_range = 0:dt:T
    ϕt = copy(ϕ0)
    for (n, t) in enumerate(time_range)
        dens = only(real(gf.density(ϕt; labels = c:c)))
        push!(densities, dens)

        ϕt = gf.time_evolve(H, dt, ϕt)
    end

    # Evaluate density at site c using Heisenberg picture
    heis_densities = ComplexF64[]
    Nop = gf.GaussianOperator(N)
    Nop += "Cdag", c, "C", c
    for (n, t) in enumerate(time_range)
        Nop_t = gf.time_evolve(H, t, Nop)
        push!(heis_densities, gf.expect(Nop_t, ϕ0))
    end
    @test heis_densities ≈ densities atol = 1.0e-8
end

@testset "Greens Function Consistency" begin
    N = 10
    H = fermion_chain_h(N)
    Nf = N ÷ 2
    E0, ϕg = gf.ground_state(H; Nf)

    # Act with C†₁ |ϕ0⟩
    Cdag = gf.CreationOperator(1:N)
    Cdag += "C†", 1
    ϕ0 = gf.apply(Cdag, ϕg)

    # Compute G>(t) with local quench approach
    dt = 0.05
    T = 100.0
    time_range = 0:dt:T

    # Compute G>(t) with local quench approach
    ϕt = gf.time_evolve(H, time_range, ϕ0)
    GG_quench =
        [-im * gf.inner(ϕ0, ϕt[n]) * exp(im * E0 * t) for (n, t) in enumerate(time_range)]

    # More explicit version looping over time steps
    GG_quench_loop = zeros(ComplexF64, length(time_range))
    ϕt = copy(ϕ0)
    for (n, t) in enumerate(time_range)
        GG_quench_loop[n] = -im * gf.inner(ϕ0, ϕt) * exp(im * E0 * t)
        ϕt = gf.time_evolve(H, dt, ϕt)
    end

    # Compute G>(t) from formula
    GG = gf.greater_greens_function(H, time_range; labels = [1])

    @test GG_quench_loop ≈ GG_quench atol = 1.0e-10
    @test GG_quench ≈ GG[:, 1, 1] atol = 1.0e-10
end

@testset "Time Range time_evolve Function" begin
    N = 10
    H = fermion_chain_h(N)
    Nf = N ÷ 2
    E0, ϕ0 = gf.ground_state(H; Nf)

    dt = 0.05
    T = 5.0
    time_range = 0:dt:T

    # Evolve step-by-step from ϕ0
    densities_loop = Float64[]
    ϕt = copy(ϕ0)
    for t in time_range
        push!(densities_loop, only(real(gf.density(ϕt; labels = 1:1))))
        ϕt = gf.time_evolve(H, dt, ϕt)
    end

    # Evolve to all time points at once from ϕ0
    ϕs = gf.time_evolve(H, time_range, ϕ0)
    densities_range =
        [only(real(gf.density(ϕs[j]; labels = 1:1))) for j in 1:length(time_range)]

    @test densities_range ≈ densities_loop atol = 1.0e-10
end

# Correlation matrix of the span of the occupied orbitals of K Φ, computed
# directly from the projector KΦ (Φ†K†KΦ)⁻¹ Φ†K† without orthonormalizing.
function evolved_correlation(H, t, ϕ)
    ϵ, V = gf.energies_states(H)
    V = Matrix(V)
    K = V * Diagonal(exp.(-im * t * ϵ)) * V'
    occ = findall(>(0.5), gf.occupancy(ϕ))
    KΦ = K * Matrix(gf.orbitals(ϕ))[:, occ]
    P = KΦ * ((KΦ' * KΦ) \ KΦ')
    return conj(P)
end

@testset "Complex Time Evolution" begin
    N = 10
    Nf = 3
    H = fermion_chain_h(N)
    E0, ϕg = gf.ground_state(H; Nf)

    # A pure state that is not an eigenstate of H
    H_quench = H + gf.add_hop(gf.GaussianOperator(N), 2, 3, 0.7)
    _, ϕ0 = gf.ground_state(H_quench; Nf)

    @testset "Orbitals stay orthonormal, particle number conserved" begin
        for t in (-2.0im, 0.5 - 1.5im, 1.0im)
            ϕt = gf.time_evolve(H, t, ϕ0)
            C = gf.correlation_matrix(ϕt; check_input = true)
            @test sum(real, gf.density(ϕt)) ≈ Nf
            @test C * C ≈ C atol = 1.0e-10
            @test Matrix(C) ≈ evolved_correlation(H, t, ϕ0) atol = 1.0e-10
        end
    end

    @testset "Large step does not overflow" begin
        ϕt = gf.time_evolve(H, -1000.0im, ϕ0)
        @test all(isfinite, Matrix(gf.orbitals(ϕt)))
        @test isnothing(gf.check_orthonormal(ϕt))
        @test sum(real, gf.density(ϕt)) ≈ Nf
    end

    @testset "Phase is preserved" begin
        # ⟨ϕ0|e^{-iHt}|ϕ0⟩ = det(Φ₀† K Φ₀) up to a positive factor
        t = 0.7 - 0.3im
        ϵ, V = gf.energies_states(H)
        K = Matrix(V) * Diagonal(exp.(-im * t * ϵ)) * Matrix(V)'
        occ = findall(>(0.5), gf.occupancy(ϕ0))
        Φ0 = Matrix(gf.orbitals(ϕ0))[:, occ]
        exact = det(Φ0' * K * Φ0)
        ovlp = gf.inner(ϕ0, gf.time_evolve(H, t, ϕ0))
        @test ovlp / abs(ovlp) ≈ exact / abs(exact)
    end

    @testset "Unoccupied orbitals listed first" begin
        # Same state with its columns reordered
        perm = sortperm(gf.occupancy(ϕ0))
        ϕp = gf.GaussianState(gf.orbitals(ϕ0)[:, perm], gf.occupancy(ϕ0)[perm])
        t = 0.3 - 1.2im
        Cp = gf.correlation_matrix(gf.time_evolve(H, t, ϕp); check_input = true)
        @test Matrix(Cp) ≈ evolved_correlation(H, t, ϕ0) atol = 1.0e-10
    end

    @testset "Imaginary time stepping reaches ground state" begin
        ϕτ = ϕ0
        for _ in 1:100
            ϕτ = gf.time_evolve(H, -0.5im, ϕτ)
        end
        @test gf.expect(H, ϕτ) ≈ E0 atol = 1.0e-8
        @test abs(gf.inner(ϕg, ϕτ)) ≈ 1 atol = 1.0e-8
    end

    @testset "Time range matches single steps" begin
        times = [0.1, 0.2 - 0.4im, -1.5im]
        ϕs = gf.time_evolve(H, times, ϕ0)
        for (j, t) in enumerate(times)
            @test Matrix(gf.orbitals(ϕs[j])) ≈ Matrix(gf.orbitals(gf.time_evolve(H, t, ϕ0)))
        end
    end

    @testset "Mixed states require real times" begin
        ρ = gf.thermal_state(H, 1.0)
        @test gf.time_evolve(H, 0.3, ρ) isa gf.GaussianState
        @test_throws ErrorException gf.time_evolve(H, -0.1im, ρ)
        @test_throws ErrorException gf.time_evolve(H, [0.1, -0.1im], ρ)
    end
end
