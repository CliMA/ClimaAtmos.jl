module ClimaAtmosFlux

import ClimaAtmos
import Flux
import JLD2

"""
    ClimaAtmos.build_mlcloud(nn_filepath, nn_param_vec)

Flux-backed `MLCloud` constructor. Loaded automatically when `Flux` is imported
alongside `ClimaAtmos`.
"""
function ClimaAtmos.build_mlcloud(nn_filepath, nn_param_vec)
    # The file stores an `Optimisers.Restructure` for a Flux network, so Flux must be
    # loaded. Only its network is read, and the restructure is rebuilt from it: JLD2
    # cannot rebuild a callable `Restructure` from the file when the installed
    # Optimisers defines that struct with other fields than the version that wrote it.
    stored_model = JLD2.load(nn_filepath)["re"].model
    _, nn_architecture = Flux.destructure(stored_model)
    return ClimaAtmos.MLCloud_constructor(nn_architecture(nn_param_vec))
end

end # module ClimaAtmosFlux
