using Test
using ClimaAtmos
using Aqua

@testset "Aqua tests (performance-specific)" begin
    # This tests that we don't accidentally run into
    # https://github.com/JuliaLang/julia/issues/29393
    # Aqua.test_unbound_args(ClimaAtmos)
    ua = Aqua.detect_unbound_args_recursively(ClimaAtmos)
    @test length(ua) == 0

    # See: https://github.com/SciML/OrdinaryDiffEq.jl/issues/1750
    # Test that we're not introducing method ambiguities across deps
    ambs = Aqua.detect_ambiguities(ClimaAtmos; recursive = true)
    pkg_match(pkgname, pkdir::Nothing) = false
    pkg_match(pkgname, pkdir::AbstractString) = occursin(pkgname, pkdir)
    filter!(x -> pkg_match("ClimaAtmos", pkgdir(last(x).module)), ambs)

    # Uncomment for debugging:
    # for method_ambiguity in ambs
    #     @show method_ambiguity
    # end
    @test length(ambs) == 0
end

@testset "Aqua tests (all)" begin
    # Some CI jobs add packages that ClimaAtmos itself does not load to [deps]
    # before testing (see test/dependencies.jl). The stale-dependency check
    # reports all of them as stale, and a package that `Pkg.develop` adds has
    # no [compat] entry, which the compat check reports. Those jobs set
    # CLIMAATMOS_SKIP_DEPS_TESTS to skip both checks; the regular CI jobs still
    # run them against an unmodified Project.toml.
    skip_deps_tests = get(ENV, "CLIMAATMOS_SKIP_DEPS_TESTS", "false") == "true"
    Aqua.test_all(
        ClimaAtmos;
        persistent_tasks = true,
        # JLD2 is loaded by the ClimaAtmosFlux extension, not by ClimaAtmos itself
        stale_deps = skip_deps_tests ? false : (; ignore = [:JLD2]),
        deps_compat = !skip_deps_tests,
    )
end

nothing
