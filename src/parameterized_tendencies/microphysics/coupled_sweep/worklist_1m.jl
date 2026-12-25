# ----------------------------------------------------------------------------
# Level-synchronous worklist form of the coupled 1M EDMFX sweep on GPUs
# ----------------------------------------------------------------------------
#
# The column sweep (`_coupled_1m_sweep!`) gives each column one thread, which
# takes the `_coupled_step_1m` of every active quadrature node of every cell in
# turn. The threads of a warp wait for one another at each of those steps, so
# the lanes that have no step to take at a node sit idle. Here the top-down
# sweep of the cells with one updraft and SGS quadrature runs one level at a
# time instead, in four kernels per level:
#
#   1. Prepare(k), one thread per column: the fall speeds, the precipitation
#      fraction, and the quadrature rule of the environment. It writes the
#      inputs of each active environment node and of the active updraft cell to
#      staging arrays and appends their staging rows to worklists
#      (`atomic_fetch_add!`).
#   2. EvalEnv(k), one thread per active environment node: `_coupled_step_1m`.
#   3. EvalUpdraft(k), one thread per active updraft cell: `_coupled_step_1m`.
#   4. Commit(k), one thread per column: the weighted sum of the node results,
#      the update of the state, and the fluxes that leave to level `k - 1`.
#
# The steps of a level are independent of one another, so the threads of the
# evaluation kernels take them without waiting for one another: thread `n`
# takes entry `n` of a worklist, and the threads past its last entry stop at
# once (`threaded_worklist`). The number of entries of each worklist stays on
# the device; the host reads only the highest active level, once per sweep.
#
# The staging rows of a column are fixed (`staging_row`), so the sum in
# Commit(k) does not depend on the order in which columns append. Commit(k)
# adds the stepped nodes of a cell to the sum of its dry nodes, whereas the
# column sweep adds both in node order, so the two sweeps agree to rounding
# error.
#
# Two arrays hold values from one level to the next: `carry`, what each cell
# hands to the cell below, and `counter`, which has its own pair of slots for
# every level, so that it is zeroed once per sweep and not between the kernels
# of two levels. The staging arrays, `prepared`, and `status` hold values of
# the current level only, from Prepare(k) to Commit(k).

# Nodes of the conditional quadrature rule, and the most quadrature nodes of a
# cell: each node of the rule is split in two at freezing.
const WL_RULE_NODES = 8
const WL_MAX_NODES = 2 * WL_RULE_NODES

# Columns of the staging arrays: the inputs `ρ`, `T`, `w_air`, `q_tot`, `q` (4),
# `S_in` (4), and `D_sed` (4) of a `_coupled_step_1m` (`write_step_inputs!`),
# and its results `q_new` (4) and `q_out` (4) (`read_step_outputs`).
const WL_INPUT_COLUMNS = 16
const WL_OUTPUT_COLUMNS = 8
# Columns of `carry`, the fluxes and fall speeds that a cell hands to the cell
# below (`write_level_carry!`), and of `prepared`, the values that Prepare(k) hands
# to Commit(k): the fall speeds of the updraft (4) and the environment (4), the
# precipitation fraction, the accumulated `q_new` (4) and `q_out` (4) of the
# dry nodes, and the water budget of the environment.
const WL_CARRY_COLUMNS = 22
const WL_PREPARED_COLUMNS = 18
# Columns of `shaft_carry` and `shaft_prepared`, which the sweeps with the
# protected precipitation shafts use. `shaft_carry` holds what the shafts of
# the cell above hand down (`write_shaft_carry!`). `shaft_prepared` holds the
# results of the updraft step and the shaft step of the current level for its
# commit, with the masses, the updraft area, and the updraft pools of the cell
# at the start of its step (`write_shaft_prepared!`).
const WL_SHAFT_CARRY_COLUMNS = 6
const WL_SHAFT_PREPARED_COLUMNS = 32
# Columns of `shaft_status`: whether the cell is in the convective cloud and
# whether it has an updraft.
const WL_SHAFT_STATUS_COLUMNS = 2
# Columns of `status`: whether the cell takes a step (1) or is inert (0), how
# its updraft is advanced (`prepare_updraft_step_1m`), and the number of its
# active environment nodes.
const WL_STATUS_ACTIVE = 1
const WL_STATUS_UPDRAFT = 2
const WL_STATUS_ENV_NODES = 3
const WL_STATUS_COLUMNS = 3

# The slots of `counter` that hold the number of entries of the two worklists
# of level `k`.
@inline env_counter_slot(k) = 2 * k - 1
@inline updraft_counter_slot(k) = 2 * k

# The staging row of environment node `node` of column `col`, of `Ncols`
# columns: node `node` of every column, in the order of the columns, before the
# next node of any. Cells stage their nodes from the first one, so the rows in
# use are next to those of neighboring columns.
@inline staging_row(col, node, Ncols) = col + Ncols * (node - 1)

"""
    Coupled1MWorklistWorkspace

Device arrays of the level-synchronous 1M EDMFX sweep
(`run_coupled_1m_edmfx_worklist!`), with `Ncols` columns:

  - `counter`: the number of entries of the worklists of level `k`, at
    `env_counter_slot(k)` for the environment nodes and at
    `updraft_counter_slot(k)` for the updraft cells.
  - `env_list`, `env_in`, `env_weight`, `env_out`: the worklist of staging rows of
    the active environment nodes, and the inputs, quadrature weight, and results
    of each row (`WL_MAX_NODES` rows per column).
  - `up_list`, `up_in`, `up_out`: the same for the updraft cells (one row per
    column).
  - `carry`: what each cell hands to the cell below, one row per column
    (`write_level_carry!`).
  - `prepared`, `status`: what Prepare(k) hands to Commit(k), one row per column
    (`WL_PREPARED_COLUMNS`, `WL_STATUS_COLUMNS`).
"""
struct Coupled1MWorklistWorkspace{C, L, M, V, MI}
    counter::C
    env_list::L
    env_in::M
    env_weight::V
    env_out::M
    up_list::L
    up_in::M
    up_out::M
    carry::M
    prepared::M
    status::MI
    shaft_carry::M
    shaft_prepared::M
    shaft_status::MI
    Ni::Int
    Nj::Int
    Ncols::Int
end
Adapt.@adapt_structure Coupled1MWorklistWorkspace

function build_coupled_1m_worklist_workspace(ρ_data::DataLayouts.VIJHWithF)
    FT = eltype(parent(ρ_data))
    Nv, Ni, Nj, Nh = size(ρ_data)
    Ncols = Ni * Nj * Nh
    capacity = WL_MAX_NODES * Ncols
    array(T, dims...) = fill!(similar(parent(ρ_data), T, dims...), zero(T))
    return Coupled1MWorklistWorkspace(
        array(Int32, updraft_counter_slot(Nv)),
        array(Int32, capacity),
        array(FT, capacity, WL_INPUT_COLUMNS),
        array(FT, capacity),
        array(FT, capacity, WL_OUTPUT_COLUMNS),
        array(Int32, Ncols),
        array(FT, Ncols, WL_INPUT_COLUMNS),
        array(FT, Ncols, WL_OUTPUT_COLUMNS),
        array(FT, Ncols, WL_CARRY_COLUMNS),
        array(FT, Ncols, WL_PREPARED_COLUMNS),
        array(Int32, Ncols, WL_STATUS_COLUMNS),
        array(FT, Ncols, WL_SHAFT_CARRY_COLUMNS),
        array(FT, Ncols, WL_SHAFT_PREPARED_COLUMNS),
        array(Int32, Ncols, WL_SHAFT_STATUS_COLUMNS),
        Ni,
        Nj,
        Ncols,
    )
end

Base.@propagate_inbounds staging_get4(m, row, col) =
    SA.SVector(m[row, col], m[row, col + 1], m[row, col + 2], m[row, col + 3])
Base.@propagate_inbounds function staging_set4!(m, row, col, v)
    m[row, col] = v[1]
    m[row, col + 1] = v[2]
    m[row, col + 2] = v[3]
    m[row, col + 3] = v[4]
    return nothing
end

# Write the inputs of one `_coupled_step_1m` to a row of a staging array.
Base.@propagate_inbounds function write_step_inputs!(m, row, ρ, T, w_air, q_tot, q, S_in, D)
    m[row, 1] = ρ
    m[row, 2] = T
    m[row, 3] = w_air
    m[row, 4] = q_tot
    staging_set4!(m, row, 5, q)
    staging_set4!(m, row, 9, S_in)
    staging_set4!(m, row, 13, D)
    return nothing
end

# The results `q_new` and `q_out` of one `_coupled_step_1m` in a row of a
# staging array.
Base.@propagate_inbounds read_step_outputs(m, row) =
    (staging_get4(m, row, 1), staging_get4(m, row, 5))

# What the cell of column `col` hands to the cell below: the condensate mass
# fluxes and the static-energy and kinetic-energy fluxes of the environment
# (`_0`) and the updraft (`_1`), their fall speeds, the precipitation fraction,
# and the area fraction of the updraft. `below` has the properties that
# `read_level_carry` returns.
Base.@propagate_inbounds function write_level_carry!(carry, col, below)
    staging_set4!(carry, col, 1, below.F_mass_0)
    carry[col, 5] = below.F_hΦ_0
    staging_set4!(carry, col, 6, below.w_0)
    carry[col, 10] = below.a_p
    staging_set4!(carry, col, 11, below.F_mass_1)
    carry[col, 15] = below.F_hΦ_1
    carry[col, 16] = below.F_K_1
    carry[col, 17] = below.F_K_0
    staging_set4!(carry, col, 18, below.w_1)
    carry[col, 22] = below.a1
    return nothing
end
Base.@propagate_inbounds read_level_carry(carry, col) = (;
    F_mass_0 = staging_get4(carry, col, 1),
    F_hΦ_0 = carry[col, 5],
    w_0 = staging_get4(carry, col, 6),
    a_p = carry[col, 10],
    F_mass_1 = staging_get4(carry, col, 11),
    F_hΦ_1 = carry[col, 15],
    F_K_1 = carry[col, 16],
    F_K_0 = carry[col, 17],
    w_1 = staging_get4(carry, col, 18),
    a1 = carry[col, 22],
)

# What an inert cell hands to the cell below: no fluxes and no precipitation,
# the empty fall speeds, and the area fraction of its updraft.
@inline function inert_level_carry(w_0::SA.SVector{4, FT}, w_1, a1) where {FT}
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    return (;
        F_mass_0 = z4,
        F_hΦ_0 = z,
        w_0,
        a_p = z,
        F_mass_1 = z4,
        F_hΦ_1 = z,
        F_K_1 = z,
        F_K_0 = z,
        w_1,
        a1,
    )
end

# One `_coupled_step_1m` per entry of a worklist. Its fields are the same on
# the host and the device, so it needs no `Adapt` rule.
struct WL1MEval{C, MP, TPS, FT} <: Function
    constraint::C
    mp::MP
    tps::TPS
    dt::FT
end

@inline function (ev::WL1MEval)(index, list, inputs, outputs)
    @inbounds begin
        row = Int(list[index])
        # The row as `write_step_inputs!` lays it out.
        step = _coupled_step_1m(
            ev.constraint, ev.mp, ev.tps,
            inputs[row, 1], inputs[row, 2], inputs[row, 3], inputs[row, 4],
            staging_get4(inputs, row, 5), staging_get4(inputs, row, 9),
            staging_get4(inputs, row, 13), ev.dt,
        )
        staging_set4!(outputs, row, 1, step.q_new)
        staging_set4!(outputs, row, 5, step.q_out)
    end
end

# The state of cell `k` that Prepare(k) and Commit(k) each read, as they do
# `edmfx_cell_entry_state`, so that it is not staged. Of the fields of cell `k`,
# Prepare(k) writes only the precipitation fraction, and Commit(k) writes the
# others after it has read them.
Base.@propagate_inbounds @inline function cell_mass_state(Yc_col, up_fvs, edmf_fvs, k::Int)
    ρ_old = Yc_col.ρ[k]
    ρq_k = SA.SVector(
        Yc_col.ρq_lcl[k], Yc_col.ρq_icl[k], Yc_col.ρq_rai[k], Yc_col.ρq_sno[k],
    )
    ρa1_k_raw = up_fvs.ρa1_fv[k]
    sub_m = _sweep_subdomain_masses(ρ_old, ρa1_k_raw, edmf_fvs.ρ1_fv[k])
    return (; ρ_old, ρqt_old = Yc_col.ρq_tot[k], ρq_k, ρa1_k_raw, sub_m)
end

# Column `C` of a staging array at the staging rows of the nodes of column `col`.
# With `C` in the type, the columns share the computation of the row on GPUs,
# whereas a view of each column would hold its offset in registers.
struct StagedColumn{C, A}
    array::A
    col::Int
    Ncols::Int
end
@inline StagedColumn{C}(array::A, col, Ncols) where {C, A} =
    StagedColumn{C, A}(array, col, Ncols)
Base.@propagate_inbounds Base.getindex(column::StagedColumn{C}, node) where {C} =
    column.array[staging_row(column.col, node, column.Ncols), C]
Base.@propagate_inbounds Base.setindex!(column::StagedColumn{C}, x, node) where {C} =
    column.array[staging_row(column.col, node, column.Ncols), C] = x

# The nodes of column `col` during their projection (`project_sgs_nodes!`). The
# columns of `env_in` hold the inputs of the steps once the active nodes are
# staged (`write_step_inputs!`); the temperature and the species are in the same
# columns before and after.
@inline function staged_sgs_nodes(worklist, col)
    (; env_in, env_weight, Ncols) = worklist
    return (;
        weight = StagedColumn{1}(env_weight, col, Ncols),
        available_water = StagedColumn{1}(env_in, col, Ncols),
        temperature = StagedColumn{2}(env_in, col, Ncols),
        cloud_excess = StagedColumn{3}(env_in, col, Ncols),
        shaft = StagedColumn{4}(env_in, col, Ncols),
        q_lcl = StagedColumn{5}(env_in, col, Ncols),
        q_icl = StagedColumn{6}(env_in, col, Ncols),
        q_rai = StagedColumn{7}(env_in, col, Ncols),
        q_sno = StagedColumn{8}(env_in, col, Ncols),
        vapor = StagedColumn{9}(env_in, col, Ncols),
    )
end

# The quadrature of `_sgs_cell_step_1m` without its steps: the inputs of the
# active nodes go to the staging rows of column `col` with their weights, and the
# dry nodes are accumulated. Returns the number of active nodes, the
# accumulated `(q_new, q_out)` of the dry nodes, and the water budget of the
# cell.
Base.@propagate_inbounds @inline function stage_env_nodes!(
    worklist,
    col::Int,
    sgs_quad,
    sgs_opts::SGSMicrophysicsOptions{FT},
    tps,
    ρ::FT,
    T0::FT,
    w_air::FT,
    q_tot0::FT,
    q0::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    D_sed::SA.SVector{4, FT},
    T′T′::FT,
    q′q′::FT,
    corr_Tq::FT,
    sgs_moments,
    α_sgs::FT,
    precip_frac::FT,
    dt::FT,
) where {FT}
    z4 = zero(SA.SVector{4, FT})
    entry = sgs_cell_step_setup(
        sgs_opts, tps, ρ, T0, q_tot0, q0, S_in, D_sed, T′T′, sgs_moments,
        precip_frac, dt,
    )
    (; q0_p, S_in_p, q_budget) = entry
    entry.is_dry && return (0, q0_p, z4, q_budget)

    prep = _sgs_prepare_cell_rule(
        sgs_opts, tps, ρ, T0, q0_p, S_in_p, T′T′, q′q′, corr_Tq,
        sgs_moments, α_sgs, entry.a_p, entry.eq_cloud_absent,
    )
    # The column's staging rows hold the nodes during projection; each active
    # node then compacts into its own row or an earlier row already read.
    nodes = staged_sgs_nodes(worklist, col)
    projection = project_sgs_nodes!(
        nodes, MS.FixedDensityEnergy(), sgs_quad, sgs_opts, tps, ρ, T0, entry, prep,
    )
    n_active = 0
    acc_new = z4
    acc_out = z4
    for n in 1:projection.M
        node = projected_node(nodes, n, projection, entry, tps, ρ, dt)
        if node.is_dry
            acc_new = acc_new + node.q_stay .* node.w
            acc_out = acc_out + node.q_fall .* node.w
        else
            n_active += 1
            row = staging_row(col, n_active, worklist.Ncols)
            write_step_inputs!(
                worklist.env_in, row, ρ, node.T, w_air, node.q_tot, node.q, node.S_in,
                entry.D_sed_p,
            )
            worklist.env_weight[row] = node.w
        end
    end
    return (n_active, acc_new, acc_out, q_budget)
end

# Whether Prepare(k) and Commit(k) leave column `col` alone: every cell above
# its highest active cell `k_top[col]` of the prescan is inert. The cell just
# above that one is still prepared, to hand the area fraction of its updraft to
# the cell below (`inert_level_carry`).
Base.@propagate_inbounds function is_above_level_carry(k_top, col, k)
    k_top_col = Int(k_top[col])
    return (k_top_col == 0) | (k > k_top_col + 1)
end

# Stage the updraft step of cell `k` of column `col` where it takes one.
Base.@propagate_inbounds function stage_updraft_step!(
    worklist, col, k, up, qt1_0, q1_0,
)
    up.code == UPDRAFT_STEPPED || return nothing
    write_step_inputs!(
        worklist.up_in, col, up.ρ, up.T, up.uvw.w, qt1_0, q1_0, up.S_in, up.D_sed,
    )
    n_before = atomic_fetch_add!(worklist.counter, updraft_counter_slot(k), 1)
    worklist.up_list[n_before + 1] = Int32(col)
    return nothing
end

# Add the `n_env` staged environment nodes of column `col` to the worklist of
# level `k`.
Base.@propagate_inbounds function list_env_nodes!(worklist, col, k, n_env)
    n_env > 0 || return nothing
    n_before = Int(atomic_fetch_add!(worklist.counter, env_counter_slot(k), n_env))
    for node in 1:n_env
        worklist.env_list[n_before + node] =
            Int32(staging_row(col, node, worklist.Ncols))
    end
    return nothing
end

Base.@propagate_inbounds function write_prepared!(
    prepared, col, w1_k, w0_k, a_p_k, acc_new, acc_out, q_budget,
)
    staging_set4!(prepared, col, 1, w1_k)
    staging_set4!(prepared, col, 5, w0_k)
    prepared[col, 9] = a_p_k
    staging_set4!(prepared, col, 10, acc_new)
    staging_set4!(prepared, col, 14, acc_out)
    prepared[col, 18] = q_budget
    return nothing
end
Base.@propagate_inbounds read_prepared(prepared, col) = (;
    w1_k = staging_get4(prepared, col, 1),
    w0_k = staging_get4(prepared, col, 5),
    a_p_k = prepared[col, 9],
    acc_new = staging_get4(prepared, col, 10),
    acc_out = staging_get4(prepared, col, 14),
    q_budget = prepared[col, 18],
)

# Add the weighted `(q_new, q_out)` of the `n_env` stepped environment nodes of
# column `col` to those of its dry nodes, in node order.
Base.@propagate_inbounds function reduce_env_nodes(
    worklist, col, n_env, acc_new, acc_out,
)
    for node in 1:n_env
        row = staging_row(col, node, worklist.Ncols)
        w_node = worklist.env_weight[row]
        (q_new, q_out) = read_step_outputs(worklist.env_out, row)
        acc_new = acc_new + q_new .* w_node
        acc_out = acc_out + q_out .* w_node
    end
    return (acc_new, acc_out)
end

# Fluxes into cell `k` through its top face, from the carry of the cell above.
@inline carry_inflow(above) = (;
    mass_1 = above.F_mass_1,
    mass_0 = above.F_mass_0,
    hΦ_1 = above.F_hΦ_1,
    K_1 = above.F_K_1,
    hΦ_0 = above.F_hΦ_0,
    K_0 = above.F_K_0,
)

# Store the grid-mean update of cell `k` and its fall speeds.
Base.@propagate_inbounds function write_cell_update!(Yc_col, pre_col, k, update)
    Yc_col.ρ[k] = update.ρ_new
    Yc_col.ρq_tot[k] = update.ρqt_new
    _set4!(
        (Yc_col.ρq_lcl, Yc_col.ρq_icl, Yc_col.ρq_rai, Yc_col.ρq_sno), k,
        update.ρq_new,
    )
    Yc_col.ρe_tot[k] = update.ρe_new
    _set4!((pre_col.ᶜwₗ, pre_col.ᶜwᵢ, pre_col.ᶜwᵣ, pre_col.ᶜwₛ), k, update.w_gs)
    return nothing
end

# Hand the outgoing fluxes and fall speeds of a committed cell to the cell
# below.
Base.@propagate_inbounds write_commit_carry!(
    carry, col, update, F_mass_out_0, w0_k, a_p_k, F_mass_out_1, F_hΦ_out_1,
    F_K_out_1, w1_k, a1,
) = write_level_carry!(
    carry,
    col,
    (;
        F_mass_0 = F_mass_out_0,
        F_hΦ_0 = update.F_e_out_0 - update.F_K_out_0,
        w_0 = w0_k,
        a_p = a_p_k,
        F_mass_1 = F_mass_out_1,
        F_hΦ_1 = F_hΦ_out_1,
        F_K_1 = F_K_out_1,
        F_K_0 = update.F_K_out_0,
        w_1 = w1_k,
        a1,
    ),
)

struct WL1MPrepare{SW, WS, KT} <: Function
    sw::SW
    worklist::WS
    k_top::KT
    k::Int
end
Adapt.@adapt_structure WL1MPrepare

@inline function (pr::WL1MPrepare)(
    index::CartesianIndex{3},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
)
    (; sw, worklist, k) = pr
    FT = typeof(sw.dt)
    col = _column_linear_index(index, worklist.Ni, worklist.Nj)
    @inbounds is_above_level_carry(pr.k_top, col, k) && return nothing
    (; up_fvs, edmf_fvs) = edmfx_sweep_columns(sw, Yc_col, edmf_col)
    @inbounds begin
        above = read_level_carry(worklist.carry, col)
        (; ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m) =
            cell_mass_state(Yc_col, up_fvs, edmf_fvs, k)
        is_inert, w1_empty, w0_empty = _check_inert_cell_1m_edmfx(
            sw, pre_col, up_fvs, edmf_fvs, k,
            ρ_old, ρqt_old, ρq_k[1], ρq_k[2], ρq_k[3], ρq_k[4],
            ρa1_k_raw, sub_m, above.F_mass_1, above.F_mass_0,
        )
        if is_inert
            # The launch requires zero empty fall speeds, so an inert cell
            # leaves its fields as they are.
            write_level_carry!(
                worklist.carry, col,
                inert_level_carry(w0_empty, w1_empty, sub_m.a1_eff),
            )
            worklist.status[col, WL_STATUS_ACTIVE] = Int32(0)
            return nothing
        end

        (; lg_k, V_k, dz_eff, inv_dz) = sweep_cell_geometry(geom_col, k, FT)
        entry = edmfx_cell_entry_state(
            sw, up_fvs, edmf_fvs, k, lg_k, ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m,
            above.F_mass_1, above.F_mass_0, above.F_hΦ_1, above.F_hΦ_0, above.a1,
        )
        (; q0_env, qt0_env, uvw0, T0_env, ρ0_env) = entry

        # Updraft: fall speeds, and the inputs of its step where it takes one.
        uₕ_k = Yc_col.uₕ[k]
        up = prepare_updraft_step_1m(
            sw, up_fvs, edmf_fvs, uₕ_k, k, ρa1_k_raw, sub_m, entry.qt1_0,
            entry.q1_0, entry.F_in_1, entry.FhΦ_1, above.w_1, lg_k, V_k, dz_eff,
            inv_dz,
        )
        stage_updraft_step!(worklist, col, k, up, entry.qt1_0, entry.q1_0)

        # Environment: fall speeds, precipitation fraction, and quadrature.
        ρa0_old = sub_m.ρa0_old
        w_mp0 = _edmfx_env_acnv_velocity(
            sw, pre_col, edmf_fvs, uₕ_k, lg_k, k, ρa1_k_raw, sub_m, q0_env, uvw0,
        )
        S_in_0 = entry.F_in_0 .* (one(FT) / (ρa0_old * V_k))
        (; a_p_cand, cloud_place, precip_place) = _subgrid_placements_1m(
            sw, pre_col, k, k == column_length(Yc_col.ρ), above.a_p,
        )
        fall0 = _fall_speeds_1m(
            MS.FixedDensityEnergy(), sw.mp, sw.tps, sw.vc, ρ0_env, T0_env, w_mp0,
            qt0_env, q0_env, S_in_0, above.w_0, dz_eff, sw.dt, cloud_place,
            precip_place,
        )
        w0_k = fall0.w
        q̄_precip =
            (
                ρa0_old * (fall0.q̄[3] + fall0.q̄[4]) +
                sub_m.ρa1_old * (up.q̄1[3] + up.q̄1[4])
            ) / max(ρ_old, floatmin(FT))
        a_p_k = _set_precip_fraction!(sw, pre_col, k, q̄_precip, a_p_cand)

        (n_env, acc_new, acc_out, q_budget) = stage_env_nodes!(
            worklist, col, sw.sgs_quad, sw.sgs_opts, sw.tps, ρ0_env, T0_env, w_mp0,
            qt0_env, q0_env, S_in_0, w0_k .* inv_dz,
            pre_col.ᶜT′T′[k], pre_col.ᶜq′q′[k], pre_col.ᶜcorr_Tq[k],
            pre_col.ᶜsgs_moments[k], pre_col.ᶜα[k], a_p_k, sw.dt,
        )
        list_env_nodes!(worklist, col, k, n_env)
        write_prepared!(
            worklist.prepared, col, up.w1_k, w0_k, a_p_k, acc_new, acc_out,
            q_budget,
        )
        worklist.status[col, WL_STATUS_ACTIVE] = Int32(1)
        worklist.status[col, WL_STATUS_UPDRAFT] = up.code
        worklist.status[col, WL_STATUS_ENV_NODES] = Int32(n_env)
    end
end

struct WL1MCommit{SW, WS, KT} <: Function
    sw::SW
    worklist::WS
    k_top::KT
    k::Int
end
Adapt.@adapt_structure WL1MCommit

@inline function (cm::WL1MCommit)(
    index::CartesianIndex{3},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
)
    (; sw, worklist, k) = cm
    FT = typeof(sw.dt)
    z4 = zero(SA.SVector{4, FT})
    col = _column_linear_index(index, worklist.Ni, worklist.Nj)
    @inbounds begin
        is_above_level_carry(cm.k_top, col, k) && return nothing
        worklist.status[col, WL_STATUS_ACTIVE] == Int32(0) && return nothing
        (; up_fvs, edmf_fvs) = edmfx_sweep_columns(sw, Yc_col, edmf_col)
        above = read_level_carry(worklist.carry, col)
        (; w1_k, w0_k, a_p_k, acc_new, acc_out, q_budget) =
            read_prepared(worklist.prepared, col)
        up_code = worklist.status[col, WL_STATUS_UPDRAFT]
        n_env = Int(worklist.status[col, WL_STATUS_ENV_NODES])

        (; ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m) =
            cell_mass_state(Yc_col, up_fvs, edmf_fvs, k)
        (; lg_k, Φ_k, V_k, A_bot) = sweep_cell_geometry(geom_col, k, FT)
        entry = edmfx_cell_entry_state(
            sw, up_fvs, edmf_fvs, k, lg_k, ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m,
            above.F_mass_1, above.F_mass_0, above.F_hΦ_1, above.F_hΦ_0, above.a1,
        )
        ρe_old = Yc_col.ρe_tot[k]

        # Updraft. Commit(k) does not need the mean contents of the updraft over
        # the step, which only set the precipitation fraction in Prepare(k).
        (q1_new, q1_out) =
            up_code == UPDRAFT_STEPPED ?
            read_step_outputs(worklist.up_out, col) : (entry.q1_0, z4)
        up_res = finish_updraft_step_1m!(
            sw, up_fvs, edmf_fvs, k, sub_m, up_code,
            _draft_uvw_at_cell(Yc_col.uₕ[k], edmf_fvs.u31_fv, k, lg_k),
            edmf_fvs.T1_fv[k], entry.qt1_0, entry.q1_0, q1_new, q1_out,
            entry.F_in_1, entry.FhΦ_1, w1_k, z4, Φ_k, V_k,
        )

        # Environment: add the stepped nodes to the dry ones in node order.
        (acc_new, acc_out) =
            reduce_env_nodes(worklist, col, n_env, acc_new, acc_out)
        res0 = _sgs_cap_accumulated_budget(acc_new, acc_out, q_budget)
        scale_0 = (sub_m.ρa0_old * V_k) / max(sw.dt, floatmin(FT))
        F_mass_out_0 = res0.q_out .* scale_0

        update = edmfx_grid_mean_cell_update!(
            sw, up_fvs, edmf_fvs, k, sub_m, ρ_old, ρqt_old, ρe_old, entry, up_res,
            res0.q_new, res0.q_out, F_mass_out_0, w0_k, carry_inflow(above),
            Φ_k, V_k,
        )
        write_cell_update!(Yc_col, pre_col, k, update)
        write_commit_carry!(
            worklist.carry, col, update, F_mass_out_0, w0_k, a_p_k,
            up_res.F_mass_out_1, up_res.F_hΦ_out_1, up_res.F_K_out_1, up_res.w1_k,
            sub_m.a1_eff,
        )
        if k == 1
            _write_surface!(
                sfc_col,
                _surface_fluxes(
                    F_mass_out_0 + up_res.F_mass_out_1,
                    update.F_e_out_0 + update.F_e_out_1,
                    A_bot,
                ),
            )
            _write_surface_partition!(
                sfc_col,
                F_mass_out_0,
                up_res.F_mass_out_1,
                zero(FT),
                A_bot,
            )
        end
    end
end

"""
    run_coupled_1m_edmfx_worklist!(worklist, compact, sw, Yc, geom, pre, edmf, sfc)

Run the 1M EDMFX sweep `sw` with SGS quadrature over all columns one level at a
time, from the highest active level of the prescan down to the surface, with
the worklist workspace `worklist` and the compaction workspace `compact` (whose prescan
gives the highest active level). The fall speeds, the precipitation fraction,
and the surface fluxes must be zero on entry and the empty fall speeds zero
(`_has_zero_empty_fall_speeds`), as for `_run_coupled_1m_edmfx_compacted!`:
inert cells are left as they are.
"""
function run_coupled_1m_edmfx_worklist!(
    worklist::Coupled1MWorklistWorkspace,
    compact::_Coupled1MColumnCompactWorkspace,
    sw::Coupled1MColumnSweep{true, true, <:Any, <:Any, false},
    Yc,
    geom,
    pre,
    edmf,
    sfc,
)
    prescan_coupled_1m_edmfx!(compact, sw, Yc, pre, edmf)
    # The one read of the device by the host: the highest active level.
    k_max = Int(maximum(compact.k_top))
    k_max > 0 || return nothing
    fill!(worklist.counter, zero(eltype(worklist.counter)))
    fill!(worklist.carry, zero(eltype(worklist.carry)))

    cols = _column_data((Yc, geom, pre, edmf, sfc))
    eval_env = WL1MEval(MS.FixedDensityEnergy(), sw.mp, sw.tps, sw.dt)
    eval_up = WL1MEval(MS.FixedPressureEnthalpy(), sw.updraft.mp_up, sw.tps, sw.dt)
    device = ClimaComms.device(Yc)
    # A plain host loop instead of `DataLayouts.foreach_level`, which does not
    # take the levels one after another from the top down on every device.
    for k in k_max:-1:1
        DataLayouts.foreach_column(
            WL1MPrepare(sw, worklist, compact.k_top, k), cols...;
            enumerate = Val(true), serial = Val(true),
        )
        threaded_worklist(
            device, eval_env, worklist.counter, env_counter_slot(k), worklist.env_list,
            worklist.env_in, worklist.env_out,
        )
        threaded_worklist(
            device, eval_up, worklist.counter, updraft_counter_slot(k), worklist.up_list,
            worklist.up_in, worklist.up_out,
        )
        DataLayouts.foreach_column(
            WL1MCommit(sw, worklist, compact.k_top, k), cols...;
            enumerate = Val(true), serial = Val(true),
        )
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Worklist kernels of the sweep with the protected precipitation shafts
# ----------------------------------------------------------------------------
#
# The shaft step of a cell follows its updraft step and precedes the staging of
# its environment nodes (`step_edmfx_precip_shaft!`), so a level takes five
# kernels:
#   1. `WL1MPrepareUpdraft`: inert-cell exit and staging of the updraft step.
#   2. `WL1MEval` over the updraft worklist.
#   3. `WL1MPrepareEnvAndShaft`: commit of the updraft, shaft step, and staging
#      of the environment nodes.
#   4. `WL1MEval` over the environment worklist.
#   5. `WL1MCommitShaft`: grid-mean update and carry to the level below.

Base.@propagate_inbounds function write_shaft_carry!(
    shaft_carry,
    col,
    F_sh,
    F_e_sh,
    w_sh,
    F_sno_sh,
    F_e_sno_sh,
    w_sno_sh,
)
    shaft_carry[col, 1] = F_sh
    shaft_carry[col, 2] = F_e_sh
    shaft_carry[col, 3] = w_sh
    shaft_carry[col, 4] = F_sno_sh
    shaft_carry[col, 5] = F_e_sno_sh
    shaft_carry[col, 6] = w_sno_sh
    return nothing
end
Base.@propagate_inbounds read_shaft_carry(shaft_carry, col) = (;
    F_sh = shaft_carry[col, 1],
    F_e_sh = shaft_carry[col, 2],
    w_sh = shaft_carry[col, 3],
    F_sno_sh = shaft_carry[col, 4],
    F_e_sno_sh = shaft_carry[col, 5],
    w_sno_sh = shaft_carry[col, 6],
)

Base.@propagate_inbounds function write_shaft_prepared!(
    sp, col, sh_step, up_res, sub_m, q1_0,
)
    staging_set4!(sp, col, 1, sh_step.q1_ode)
    sp[col, 5] = sh_step.ρa1_new_eff
    sp[col, 6] = sh_step.qt1_new_eff
    sp[col, 7] = sh_step.ρe1_post
    staging_set4!(sp, col, 8, up_res.F_mass_out_1)
    sp[col, 12] = up_res.F_hΦ_out_1
    sp[col, 13] = up_res.F_K_out_1
    sp[col, 14] = sh_step.ρq_sh_0
    sp[col, 15] = sh_step.ρq_sh_new
    sp[col, 16] = sh_step.F_sh_out
    sp[col, 17] = sh_step.w_sh_k
    sp[col, 18] = sh_step.ρq_sno_sh_0
    sp[col, 19] = sh_step.ρq_sno_sh_new
    sp[col, 20] = sh_step.F_sno_sh_out
    sp[col, 21] = sh_step.w_sno_sh_k
    staging_set4!(sp, col, 22, sh_step.q0_env)
    sp[col, 26] = sub_m.ρa0_old
    sp[col, 27] = sub_m.ρa1_old
    sp[col, 28] = sub_m.a1_eff
    staging_set4!(sp, col, 29, q1_0)
    return nothing
end
Base.@propagate_inbounds read_shaft_prepared(sp, col) = (;
    q1_ode = staging_get4(sp, col, 1),
    ρa1_new_eff = sp[col, 5],
    qt1_new_eff = sp[col, 6],
    ρe1_post = sp[col, 7],
    F_mass_out_1 = staging_get4(sp, col, 8),
    F_hΦ_out_1 = sp[col, 12],
    F_K_out_1 = sp[col, 13],
    ρq_sh_0 = sp[col, 14],
    ρq_sh_new = sp[col, 15],
    F_sh_out = sp[col, 16],
    w_sh_k = sp[col, 17],
    ρq_sno_sh_0 = sp[col, 18],
    ρq_sno_sh_new = sp[col, 19],
    F_sno_sh_out = sp[col, 20],
    w_sno_sh_k = sp[col, 21],
    q0_env = staging_get4(sp, col, 22),
    ρa0_old = sp[col, 26],
    ρa1_old = sp[col, 27],
    a1_eff = sp[col, 28],
    q1_0 = staging_get4(sp, col, 29),
)

struct WL1MPrepareUpdraft{SW, WS, KT} <: Function
    sw::SW
    worklist::WS
    k_top::KT
    k::Int
end
Adapt.@adapt_structure WL1MPrepareUpdraft

@inline function (pr::WL1MPrepareUpdraft)(
    index::CartesianIndex{3},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
)
    (; sw, worklist, k) = pr
    FT = typeof(sw.dt)
    z = zero(FT)
    col = _column_linear_index(index, worklist.Ni, worklist.Nj)
    @inbounds is_above_level_carry(pr.k_top, col, k) && return nothing
    (; up_fvs, edmf_fvs) = edmfx_sweep_columns(sw, Yc_col, edmf_col)
    @inbounds begin
        above = read_level_carry(worklist.carry, col)
        sh_above = read_shaft_carry(worklist.shaft_carry, col)
        (; ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m) =
            cell_mass_state(Yc_col, up_fvs, edmf_fvs, k)
        is_inert, w1_empty, w0_empty = _check_inert_cell_1m_edmfx(
            sw, pre_col, up_fvs, edmf_fvs, k,
            ρ_old, ρqt_old, ρq_k[1], ρq_k[2], ρq_k[3], ρq_k[4],
            ρa1_k_raw, sub_m, above.F_mass_1, above.F_mass_0,
            sh_above.F_sh, sh_above.F_sno_sh,
        )
        if is_inert
            write_level_carry!(
                worklist.carry, col,
                inert_level_carry(w0_empty, w1_empty, sub_m.a1_eff),
            )
            write_shaft_carry!(worklist.shaft_carry, col, z, z, z, z, z, z)
            worklist.status[col, WL_STATUS_ACTIVE] = Int32(0)
            return nothing
        end

        (; lg_k, V_k, dz_eff, inv_dz) = sweep_cell_geometry(geom_col, k, FT)
        entry = edmfx_cell_entry_state(
            sw, up_fvs, edmf_fvs, k, lg_k, ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m,
            above.F_mass_1, above.F_mass_0, above.F_hΦ_1, above.F_hΦ_0, above.a1,
        )
        uₕ_k = Yc_col.uₕ[k]
        up = prepare_updraft_step_1m(
            sw, up_fvs, edmf_fvs, uₕ_k, k, ρa1_k_raw, sub_m, entry.qt1_0,
            entry.q1_0, entry.F_in_1, entry.FhΦ_1, above.w_1, lg_k, V_k, dz_eff,
            inv_dz,
        )
        stage_updraft_step!(worklist, col, k, up, entry.qt1_0, entry.q1_0)
        staging_set4!(worklist.prepared, col, 1, up.w1_k)
        # `WL1MPrepareEnvAndShaft` reads the mean updraft precipitation from
        # `shaft_prepared[col, 1]` before it writes the column.
        worklist.shaft_prepared[col, 1] = up.q̄1[3] + up.q̄1[4]
        worklist.status[col, WL_STATUS_ACTIVE] = Int32(1)
        worklist.status[col, WL_STATUS_UPDRAFT] = up.code
    end
end

struct WL1MPrepareEnvAndShaft{SW, WS, KT} <: Function
    sw::SW
    worklist::WS
    k_top::KT
    k::Int
end
Adapt.@adapt_structure WL1MPrepareEnvAndShaft

@inline function (pr::WL1MPrepareEnvAndShaft)(
    index::CartesianIndex{3},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
)
    (; sw, worklist, k) = pr
    FT = typeof(sw.dt)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    col = _column_linear_index(index, worklist.Ni, worklist.Nj)
    @inbounds begin
        is_above_level_carry(pr.k_top, col, k) && return nothing
        worklist.status[col, WL_STATUS_ACTIVE] == Int32(0) && return nothing
        (; up_fvs, edmf_fvs) = edmfx_sweep_columns(sw, Yc_col, edmf_col)
        above = read_level_carry(worklist.carry, col)
        sh_above = read_shaft_carry(worklist.shaft_carry, col)
        prepared = worklist.prepared
        sp = worklist.shaft_prepared
        w1_k = staging_get4(prepared, col, 1)
        q̄1_precip = sp[col, 1]
        up_code = worklist.status[col, WL_STATUS_UPDRAFT]

        (; ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m) =
            cell_mass_state(Yc_col, up_fvs, edmf_fvs, k)
        (; lg_k, Φ_k, V_k, A_bot, dz_eff, inv_dz) =
            sweep_cell_geometry(geom_col, k, FT)
        entry = edmfx_cell_entry_state(
            sw, up_fvs, edmf_fvs, k, lg_k, ρ_old, ρqt_old, ρq_k, ρa1_k_raw, sub_m,
            above.F_mass_1, above.F_mass_0, above.F_hΦ_1, above.F_hΦ_0, above.a1,
        )
        (; q0_env, qt0_env, F_in_0, uvw0, T0_env, ρ0_env) = entry
        uₕ_k = Yc_col.uₕ[k]

        (q1_new, q1_out) =
            up_code == UPDRAFT_STEPPED ?
            read_step_outputs(worklist.up_out, col) : (entry.q1_0, z4)
        up_res = finish_updraft_step_1m!(
            sw, up_fvs, edmf_fvs, k, sub_m, up_code,
            _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k),
            edmf_fvs.T1_fv[k], entry.qt1_0, entry.q1_0, q1_new, q1_out,
            entry.F_in_1, entry.FhΦ_1, w1_k, z4, Φ_k, V_k,
        )

        ρa0_old = sub_m.ρa0_old
        w_mp0 = _edmfx_env_acnv_velocity(
            sw, pre_col, edmf_fvs, uₕ_k, lg_k, k, ρa1_k_raw, sub_m,
            q0_env, uvw0,
        )
        sh_step = step_edmfx_precip_shaft!(
            sw, up_fvs, edmf_fvs, geom_col, k, sub_m, up_res,
            uₕ_k, lg_k, Φ_k, V_k, A_bot, dz_eff, inv_dz,
            ρ0_env, T0_env, q0_env, qt0_env, F_in_0, above.w_0,
            sh_above.F_sh, sh_above.w_sh, sh_above.F_sno_sh, sh_above.w_sno_sh,
        )
        q0_env_eff = sh_step.q0_env
        qt0_env_eff = sh_step.qt0_env
        F_in_0_eff = sh_step.F_in_0
        w_above_0_eff = sh_step.w_above_0

        S_in_0 = F_in_0_eff .* (one(FT) / (ρa0_old * V_k))
        (; a_p_cand, cloud_place, precip_place) = _subgrid_placements_1m(
            sw, pre_col, k, k == column_length(Yc_col.ρ), above.a_p,
        )
        fall0 = _fall_speeds_1m(
            MS.FixedDensityEnergy(), sw.mp, sw.tps, sw.vc, ρ0_env, T0_env, w_mp0,
            qt0_env_eff, q0_env_eff, S_in_0, w_above_0_eff, dz_eff, sw.dt,
            cloud_place, precip_place,
        )
        w0_k = fall0.w
        q_p_num = add_shaft_precip(
            ρa0_old * (fall0.q̄[3] + fall0.q̄[4]) + sub_m.ρa1_old * q̄1_precip,
            ρ0_env,
            sh_step,
        )
        q̄_precip = q_p_num / max(ρ_old, floatmin(FT))
        a_p_k = _set_precip_fraction!(sw, pre_col, k, q̄_precip, a_p_cand)

        (n_env, acc_new, acc_out, q_budget) = stage_env_nodes!(
            worklist, col, sw.sgs_quad, sw.sgs_opts, sw.tps, ρ0_env, T0_env, w_mp0,
            qt0_env_eff, q0_env_eff, S_in_0, w0_k .* inv_dz,
            pre_col.ᶜT′T′[k], pre_col.ᶜq′q′[k], pre_col.ᶜcorr_Tq[k],
            pre_col.ᶜsgs_moments[k], pre_col.ᶜα[k], a_p_k, sw.dt,
        )
        list_env_nodes!(worklist, col, k, n_env)
        write_prepared!(
            prepared, col, up_res.w1_k, w0_k, a_p_k, acc_new, acc_out, q_budget,
        )

        write_shaft_prepared!(sp, col, sh_step, up_res, sub_m, entry.q1_0)

        worklist.status[col, WL_STATUS_ENV_NODES] = Int32(n_env)
        worklist.shaft_status[col, 1] = Int32(sh_step.in_conv_cloud)
        worklist.shaft_status[col, 2] = Int32(sub_m.has_updraft)
    end
end

struct WL1MCommitShaft{SW, WS, KT} <: Function
    sw::SW
    worklist::WS
    k_top::KT
    k::Int
end
Adapt.@adapt_structure WL1MCommitShaft

@inline function (cm::WL1MCommitShaft)(
    index::CartesianIndex{3},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
)
    (; sw, worklist, k) = cm
    FT = typeof(sw.dt)
    z = zero(FT)
    col = _column_linear_index(index, worklist.Ni, worklist.Nj)
    @inbounds begin
        is_above_level_carry(cm.k_top, col, k) && return nothing
        worklist.status[col, WL_STATUS_ACTIVE] == Int32(0) && return nothing
        (; up_fvs, edmf_fvs) = edmfx_sweep_columns(sw, Yc_col, edmf_col)
        above = read_level_carry(worklist.carry, col)
        sh_above = read_shaft_carry(worklist.shaft_carry, col)
        (; w1_k, w0_k, a_p_k, acc_new, acc_out, q_budget) =
            read_prepared(worklist.prepared, col)
        n_env = Int(worklist.status[col, WL_STATUS_ENV_NODES])

        (;
            q1_ode, ρa1_new_eff, qt1_new_eff, ρe1_post, F_mass_out_1,
            F_hΦ_out_1, F_K_out_1, ρq_sh_0, ρq_sh_new, F_sh_out, w_sh_k,
            ρq_sno_sh_0, ρq_sno_sh_new, F_sno_sh_out, w_sno_sh_k, q0_env,
            ρa0_old, ρa1_old, a1_eff, q1_0,
        ) = read_shaft_prepared(worklist.shaft_prepared, col)
        in_conv_cloud = worklist.shaft_status[col, 1] != Int32(0)
        has_updraft = worklist.shaft_status[col, 2] != Int32(0)

        ρ_old = Yc_col.ρ[k]
        ρqt_old = Yc_col.ρq_tot[k]
        ρq_gs_pos = SA.SVector{4, FT}(
            max(z, Yc_col.ρq_lcl[k]),
            max(z, Yc_col.ρq_icl[k]),
            max(z, Yc_col.ρq_rai[k]),
            max(z, Yc_col.ρq_sno[k]),
        )
        (; lg_k, Φ_k, V_k, A_bot) = sweep_cell_geometry(geom_col, k, FT)
        sub_m = (; ρa0_old, ρa1_old, a1_eff, has_updraft)
        uvw0 = Geometry.UVWVector(edmf_fvs.u0_fv[k], lg_k)
        entry = (; ρq_gs_pos, q0_env, q1_0, uvw0)
        ρe_old = Yc_col.ρe_tot[k]

        (acc_new, acc_out) =
            reduce_env_nodes(worklist, col, n_env, acc_new, acc_out)
        res0 = _sgs_cap_accumulated_budget(acc_new, acc_out, q_budget)
        scale_0 = (sub_m.ρa0_old * V_k) / max(sw.dt, floatmin(FT))
        F_mass_out_0 = res0.q_out .* scale_0

        up_res = (;
            F_mass_out_1,
            F_hΦ_out_1,
            F_K_out_1,
            w1_k,
            q1_ode,
            ρa1_new_eff,
            qt1_new_eff,
            ρe1_post,
        )
        shaft = (;
            F_sh_in = sh_above.F_sh,
            F_sh_out,
            F_e_sh_in = sh_above.F_e_sh,
            ρq_sh_0,
            ρq_sh_new,
            w_sh_k,
            F_sno_sh_in = sh_above.F_sno_sh,
            F_sno_sh_out,
            F_e_sno_sh_in = sh_above.F_e_sno_sh,
            ρq_sno_sh_0,
            ρq_sno_sh_new,
            w_sno_sh_k,
            in_conv_cloud,
        )
        update = edmfx_grid_mean_cell_update!(
            sw, up_fvs, edmf_fvs, k, sub_m, ρ_old, ρqt_old, ρe_old, entry,
            up_res, res0.q_new, res0.q_out, F_mass_out_0, w0_k,
            carry_inflow(above), Φ_k, V_k, shaft,
        )
        write_cell_update!(Yc_col, pre_col, k, update)
        write_commit_carry!(
            worklist.carry, col, update, F_mass_out_0, w0_k, a_p_k, F_mass_out_1,
            F_hΦ_out_1, F_K_out_1, w1_k, sub_m.a1_eff,
        )
        write_shaft_carry!(
            worklist.shaft_carry,
            col,
            F_sh_out,
            update.F_e_out_sh,
            w_sh_k,
            F_sno_sh_out,
            update.F_e_out_sno_sh,
            w_sno_sh_k,
        )
        if k == 1
            F_mass_sfc, F_e_sfc = add_shaft_surface_fluxes(
                F_mass_out_0 + F_mass_out_1,
                update.F_e_out_0 + update.F_e_out_1,
                F_sh_out,
                F_sno_sh_out,
                update.F_e_out_sh,
                update.F_e_out_sno_sh,
            )
            _write_surface!(sfc_col, _surface_fluxes(F_mass_sfc, F_e_sfc, A_bot))
            _write_surface_partition!(
                sfc_col,
                F_mass_out_0,
                F_mass_out_1,
                max(zero(FT), F_sh_out) + max(zero(FT), F_sno_sh_out),
                A_bot,
            )
        end
    end
end

function run_coupled_1m_edmfx_worklist!(
    worklist::Coupled1MWorklistWorkspace,
    compact::_Coupled1MColumnCompactWorkspace,
    sw::Coupled1MColumnSweep{true, true, <:Any, <:Any, true},
    Yc,
    geom,
    pre,
    edmf,
    sfc,
)
    prescan_coupled_1m_edmfx!(compact, sw, Yc, pre, edmf)
    k_max = Int(maximum(compact.k_top))
    k_max > 0 || return nothing
    fill!(worklist.counter, zero(eltype(worklist.counter)))
    fill!(worklist.carry, zero(eltype(worklist.carry)))
    fill!(worklist.shaft_carry, zero(eltype(worklist.shaft_carry)))

    cols = _column_data((Yc, geom, pre, edmf, sfc))
    eval_env = WL1MEval(MS.FixedDensityEnergy(), sw.mp, sw.tps, sw.dt)
    eval_up = WL1MEval(MS.FixedPressureEnthalpy(), sw.updraft.mp_up, sw.tps, sw.dt)
    device = ClimaComms.device(Yc)
    for k in k_max:-1:1
        DataLayouts.foreach_column(
            WL1MPrepareUpdraft(sw, worklist, compact.k_top, k), cols...;
            enumerate = Val(true), serial = Val(true),
        )
        threaded_worklist(
            device, eval_up, worklist.counter, updraft_counter_slot(k), worklist.up_list,
            worklist.up_in, worklist.up_out,
        )
        DataLayouts.foreach_column(
            WL1MPrepareEnvAndShaft(sw, worklist, compact.k_top, k), cols...;
            enumerate = Val(true), serial = Val(true),
        )
        threaded_worklist(
            device, eval_env, worklist.counter, env_counter_slot(k), worklist.env_list,
            worklist.env_in, worklist.env_out,
        )
        DataLayouts.foreach_column(
            WL1MCommitShaft(sw, worklist, compact.k_top, k), cols...;
            enumerate = Val(true), serial = Val(true),
        )
    end
    return nothing
end

"""
    threaded_worklist(device, f, counter, slot, list, inputs, outputs)

Call `f(index, list, inputs, outputs)` for every `index` of the entries of the
worklist `list`, whose number is `counter[slot]` (`atomic_fetch_add!`) and at
most the length of `list`.

On GPUs, the kernel is launched with one thread per element of `list`, each of
which reads `counter[slot]` on the device, so the host does not wait for the
loop that filled the worklist.
"""
function threaded_worklist(device, f::F, counter, slot, list, inputs, outputs) where {F}
    launched =
        device isa ClimaComms.AbstractCPUDevice ?
        min(Int(@inbounds counter[slot]), length(list)) : length(list)
    ClimaComms.@threaded device for index in 1:launched
        if index <= @inbounds counter[slot]
            f(index, list, inputs, outputs)
        end
    end
    return nothing
end

"""
    atomic_fetch_add!(counter, slot, n)

Atomically add `n` to `counter[slot]`, and return the value that it held before.

Threads that each call `first = atomic_fetch_add!(counter, slot, n)` get their
own range `(first + 1):(first + n)` of a worklist, whichever order they run in,
and leave the number of entries of the worklist in `counter[slot]`
(`threaded_worklist`). The range is not checked against the size of the
worklist.
"""
Base.@propagate_inbounds function atomic_fetch_add!(
    counter::AbstractArray{T},
    slot::Integer,
    n::Integer,
) where {T <: Integer}
    # Atomix does not check the bounds of the reference that it modifies.
    @boundscheck checkbounds(counter, slot)
    reference = Atomix.IndexableRef(counter, (Int(slot),))
    return first(Atomix.modify!(reference, +, convert(T, n)))
end
