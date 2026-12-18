redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false)))

import ClimaTimeSteppers as CTS
_dynamics_integrator(i::CTS.TimeStepperIntegrator) =
    i.cache isa CTS.OperatorSplittingCache ? first(i.cache.integrators) : i
_dynamics_integrator(i) = i
function get_W(i::CTS.TimeStepperIntegrator)
    c = _dynamics_integrator(i).cache
    return hasproperty(c, :W) ? c.W : c.newtons_method_cache.j
end
get_W(i) = i.cache.W
f_args(i, f::CTS.ForwardEulerODEFunction) = (copy(i.u), i.u, i.p, i.t, i.dt)
f_args(i, f) = (similar(i.u), i.u, i.p, i.t)

r_args(i, f::CTS.ForwardEulerODEFunction) =
    (copy(i.u), copy(i.u), i.u, i.p, i.t, i.dt)
r_args(i, f) = (similar(i.u), similar(i.u), i.u, i.p, i.t)

implicit_args(i::CTS.TimeStepperIntegrator) = f_args(i, implicit_fun(i))
implicit_args(i) = f_args(i, i.f.f1)
remaining_args(i::CTS.TimeStepperIntegrator) = r_args(i, remaining_fun(i))
remaining_args(i) = r_args(i, i.f.f2)
wfact_fun(i) = implicit_fun(i).Wfact
implicit_fun(i::CTS.TimeStepperIntegrator) =
    _dynamics_integrator(i).sol.prob.f.T_imp!
implicit_fun(i) = i.sol.prob.f.f1
remaining_fun(i::CTS.TimeStepperIntegrator) =
    _dynamics_integrator(i).sol.prob.f.T_exp_T_lim!
remaining_fun(i) = i.sol.prob.f.f2
