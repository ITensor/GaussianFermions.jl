import GaussianFermions as gf
using LinearAlgebra: eigvals, norm
using Test

include("utilities/hamiltonians.jl")

@testset "Ground State" begin
    # Test ground state of a 1D chain
    N = 10
    H = fermion_chain_h(N)
    Nf = N ÷ 2
    E0, ϕ0 = gf.ground_state(H; Nf)
    @test gf.expect(H, ϕ0) ≈ E0

    # 1D electron chain
    H = electron_chain_h(N)
    Nf = N ÷ 2
    E0, ϕ0 = gf.ground_state(H; Nf)
    @test gf.expect(H, ϕ0) ≈ E0

    # Test for 2D square lattice
    H_graph = square_lattice_h(4)
    Nsites = length(gf.labels(H_graph))
    Nf_graph = Nsites ÷ 2
    E0_graph, ϕ0_graph = gf.ground_state(H_graph; Nf = Nf_graph)
    @test gf.expect(H_graph, ϕ0_graph) ≈ E0_graph
    @test gf.labels(ϕ0_graph) == gf.labels(H_graph)
end

@testset "Entanglement and Bond Dimension" begin
    N = 10
    H = fermion_chain_h(N)
    E0, ϕ0 = gf.ground_state(H; Nf = N ÷ 2)

    region_A = 1:(N ÷ 2)
    @test gf.entanglement(ϕ0, region_A) > 0

    cutoff = 1.0e-7
    χ, trunc_err = gf.bond_dimension(ϕ0, region_A, cutoff)
    @test trunc_err < cutoff
    @test 10 < χ < 30

    # The reduced occupations are the eigenvalues of the reduced correlation
    # matrix, whichever of the two equivalent matrices was diagonalized: a region
    # smaller than the orbital count (1:3) and one larger than it (4:10).
    for region in (1:3, 4:N)
        ν = gf.reduced_occupations(ϕ0, region)
        ν_direct = real(eigvals(Matrix(gf.correlation_matrix(ϕ0; labels = region))))
        @test sort(filter(x -> x > 1.0e-12, ν)) ≈ sort(filter(x -> x > 1.0e-12, ν_direct))
        @test gf.entanglement(ν) ≈ gf.entanglement(ϕ0, region)
        @test gf.bond_dimension(ν, cutoff) == gf.bond_dimension(ϕ0, region, cutoff)
    end
    # A pure state is equally entangled on either side of a cut.
    @test gf.entanglement(ϕ0, 1:3) ≈ gf.entanglement(ϕ0, 4:N)
    @test first(gf.bond_dimension(ϕ0, 1:3, cutoff)) ==
        first(gf.bond_dimension(ϕ0, 4:N, cutoff))

    # Mixed states go through the same helper.
    ϕβ = gf.thermal_state(H, 2.0)
    ν_direct = real(eigvals(Matrix(gf.correlation_matrix(ϕβ; labels = 4:N))))
    @test sort(gf.reduced_occupations(ϕβ, 4:N)) ≈ sort(ν_direct)
end

@testset "Correlation Matrix Input Check" begin
    N = 8
    H = fermion_chain_h(N)
    _, ϕ = gf.ground_state(H; Nf = 3)
    C = gf.correlation_matrix(ϕ)
    @test gf.correlation_matrix(ϕ; check_input = true) ≈ C
    @test gf.density(ϕ; check_input = true) ≈ gf.density(ϕ)

    # Orbitals that are not orthonormal
    bad_orbs = copy(gf.orbitals(ϕ))
    bad_orbs[:, 1] .*= 2
    ϕ_bad = gf.GaussianState(bad_orbs, gf.occupancy(ϕ))
    @test_throws ErrorException gf.correlation_matrix(ϕ_bad; check_input = true)
    @test_throws ErrorException gf.density(ϕ_bad; check_input = true)
    # No check by default
    @test !(Matrix(gf.correlation_matrix(ϕ_bad)) ≈ Matrix(C))
end

@testset "Norm Tracking" begin
    N = 8
    H = fermion_chain_h(N)
    _, ψ = gf.ground_state(H; Nf = 3)
    C = Matrix(gf.correlation_matrix(ψ))

    @testset "Scalar multiplication" begin
        for a in (2.0, -1.0, 2.0im, -0.5 + 0.3im, 3)
            aψ = a * ψ
            @test gf.trace(aψ) ≈ abs2(a)
            @test gf.norm(aψ) ≈ abs(a)
            @test gf.inner(ψ, aψ) ≈ a
            @test gf.inner(aψ, aψ) ≈ abs2(a)
            @test Matrix(gf.correlation_matrix(aψ; check_input = true)) ≈ C
            @test gf.inner(ψ, ψ * a) ≈ a
        end
        @test gf.trace(0 * ψ) == 0
        @test gf.logtrace(gf.normalize(2.0im * ψ)) == 0

        _, vac = gf.ground_state(H; Nf = 0)
        @test gf.trace(2.0 * vac) ≈ 4
        @test_throws ErrorException -1.0 * vac
        @test_throws ErrorException 2.0 * gf.thermal_state(H, 1.0)
    end

    @testset "Properties depend only on the ray" begin
        ψ2 = 2.0im * ψ
        @test gf.density(ψ2) ≈ gf.density(ψ)
        @test gf.expect(H, ψ2) ≈ gf.expect(H, ψ)
        @test gf.reduced_occupations(ψ2, 1:4) ≈ gf.reduced_occupations(ψ, 1:4)
        @test gf.entanglement(ψ2, 1:4) ≈ gf.entanglement(ψ, 1:4)
    end

    @testset "Creation and annihilation scale with the norm" begin
        ψ2 = 2.0im * ψ
        v = randn(N)
        for op in (gf.CreationOperator(1:N, v), gf.AnnihilationOperator(1:N, v))
            ϕ = gf.apply(op, ψ)
            ϕ2 = gf.apply(op, ψ2)
            @test gf.trace(ϕ2) ≈ 4 * gf.trace(ϕ)
            @test gf.correlation_matrix(ϕ2; check_input = true) ≈ gf.correlation_matrix(ϕ)
            @test gf.inner(ϕ, ϕ2) ≈ 2im * gf.trace(ϕ)
        end
    end

    @testset "Norms beyond Float64 range" begin
        big = gf.GaussianState(gf.orbitals(ψ), gf.occupancy(ψ); logtrace = 2000.0)
        @test gf.trace(big) == Inf
        @test gf.logtrace(big) == 2000.0
        @test gf.density(big) ≈ gf.density(ψ)
    end
end

@testset "loginner" begin
    N = 8
    H = fermion_chain_h(N)
    E0, ψ = gf.ground_state(H; Nf = 3)
    ψt = gf.time_evolve(H + gf.add_hop(gf.GaussianOperator(N), 2, 3, 0.7), 0.4 - 0.2im, ψ)

    @testset "Agrees with inner" begin
        for (ϕ1, ϕ2) in ((ψ, ψ), (ψ, ψt), (ψt, ψ), (ψ, -2.0 * ψ), (ψt, 0.5im * ψt))
            @test exp(gf.loginner(ϕ1, ϕ2)) ≈ gf.inner(ϕ1, ϕ2)
        end
        @test gf.loginner(ψ, -1.0 * ψ) ≈ π * im
        @test gf.loginner(ψ, 0 * ψ) == -Inf
        # inner keeps real results real
        @test gf.inner(ψ, -2.0 * ψ) isa Float64
    end

    @testset "Large norms" begin
        # ⟨ψ|e^{-τH}|ψ⟩ = e^{-τE0} overflows Float64 for τ = 1000
        τ = 1000.0
        ψτ = gf.time_evolve(H, -τ * im, ψ)
        @test real(gf.loginner(ψ, ψτ)) ≈ -τ * E0
        @test abs(imag(gf.loginner(ψ, ψτ))) < 1.0e-10
        @test isinf(abs(gf.inner(ψ, ψτ)))
    end

    @testset "Small orbital overlaps" begin
        # Occupied orbitals e_k and cos(θ) e_k + sin(θ) e_{n+k}, k = 1..n, whose
        # overlap cos(θ)^n underflows Float64
        n = 400
        θ = acos(0.1)
        Φ1 = zeros(2n, n)
        Φ2 = zeros(2n, n)
        for k in 1:n
            Φ1[k, k] = 1
            Φ2[k, k] = cos(θ)
            Φ2[n + k, k] = sin(θ)
        end
        named(Φ) = gf.NamedArray(Φ, (1:(2n), 1:n), ("Labels", "Orbitals"))
        ϕ1 = gf.GaussianState(named(Φ1), ones(n))
        ϕ2 = gf.GaussianState(named(Φ2), ones(n))
        @test gf.inner(ϕ1, ϕ2) == 0
        @test gf.loginner(ϕ1, ϕ2) ≈ n * log(cos(θ))
    end
end

@testset "Only Occupied Orbitals Are Stored" begin
    N = 8
    Nf = 3
    H = fermion_chain_h(N)
    E0, ψ = gf.ground_state(H; Nf)
    tol = gf.default_tolerance()

    @testset "Ground states" begin
        @test size(gf.orbitals(ψ)) == (N, Nf)
        @test all(==(1), gf.occupancy(ψ))
        @test gf.ispure(ψ)
        @test gf.nparticles(ψ) == Nf
        @test gf.expect(H, ψ) ≈ E0
        _, vac = gf.ground_state(H; Nf = 0)
        @test size(gf.orbitals(vac)) == (N, 0)
        @test gf.nparticles(vac) == 0
        @test gf.inner(vac, vac) ≈ 1
    end

    @testset "Constructor drops unoccupied orbitals" begin
        # All N eigenvectors, with the empty ones listed first
        ϵ, V = gf.energies_states(H)
        f = [zeros(N - Nf); ones(Nf)]
        ϕ = gf.GaussianState(V[:, [(Nf + 1):N; 1:Nf]], f)
        @test size(gf.orbitals(ϕ)) == (N, Nf)
        @test gf.inner(ψ, ϕ) ≈ 1

        # The threshold is default_tolerance()
        ρ = gf.GaussianState(V[:, 1:3], [1.0, tol / 10, 10 * tol])
        @test gf.occupancy(ρ) == [1.0, 10 * tol]
        @test !gf.ispure(ρ)
        @test gf.ispure(gf.GaussianState(V[:, 1:2], [1.0, 1 - tol / 10]))
    end

    @testset "Thermal states" begin
        ρ = gf.thermal_state(H, 1.0)
        @test size(gf.orbitals(ρ)) == (N, N)
        @test !gf.ispure(ρ)
        # At low temperature only levels with occupancy above the tolerance are kept
        _, ψhalf = gf.ground_state(H; Nf = N ÷ 2)
        ρ_cold = gf.thermal_state(H, 100.0)
        @test gf.ispure(ρ_cold)
        @test size(gf.orbitals(ρ_cold)) == (N, N ÷ 2)
        @test gf.correlation_matrix(ρ_cold) ≈ gf.correlation_matrix(ψhalf)
    end

    @testset "Creation and annihilation" begin
        v = randn(N)
        ψ_plus = gf.apply(gf.CreationOperator(1:N, v), ψ)
        @test size(gf.orbitals(ψ_plus)) == (N, Nf + 1)
        @test gf.nparticles(ψ_plus) == Nf + 1
        ψ_minus = gf.apply(gf.AnnihilationOperator(1:N, v), ψ)
        @test size(gf.orbitals(ψ_minus)) == (N, Nf - 1)
        @test gf.nparticles(ψ_minus) == Nf - 1

        # Down to the vacuum and back
        _, ψ1 = gf.ground_state(H; Nf = 1)
        vac = gf.apply(gf.AnnihilationOperator(1:N, v), ψ1)
        @test size(gf.orbitals(vac)) == (N, 0)
        @test gf.trace(vac) ≈ abs2(v' * Matrix(gf.orbitals(ψ1))[:, 1])
        @test size(gf.orbitals(gf.apply(gf.CreationOperator(1:N, v), vac))) == (N, 1)

        ρ = gf.thermal_state(H, 1.0)
        @test_throws ErrorException gf.apply(gf.CreationOperator(1:N, v), ρ)
        @test_throws ErrorException gf.apply(gf.AnnihilationOperator(1:N, v), ρ)
    end
end
