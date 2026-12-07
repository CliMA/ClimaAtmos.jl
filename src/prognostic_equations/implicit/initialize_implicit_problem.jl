#####
##### Initialize implicit problem
#####

import ClimaCore
import ClimaCore: Fields, Spaces

"""
    initialize_implicit_stage_problem!(Y, p, dtγ)

Record the post-DSS stage-entry specific internal-plus-kinetic energy `ê` from
`Y` for the post-ARK vertical energy transport step, without mutating `Y`, and
return `nothing`.

Registered as the `initialize_imp!` hook of `ClimaODEFunction` so it runs once
at the start of each implicit stage after the pre-implicit DSS (accepting the
post-hook `dss!`/`constrain_state!`/`cache_imp!` pass in `ClimaTimeSteppers`).
"""
function initialize_implicit_stage_problem!(Y, p, dtγ)
    record_implicit_stage_entry_energy!(Y, p)
    return nothing
end
