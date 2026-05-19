using AbstractGPs
using UncertaintyQuantification
using Optim
using LinearAlgebra
using Metaheuristics
using DataFrames
using Plots
import CairoMakie

#=
Generalized CABO (Collaborative and Adaptive Bayesian Optimization)
- u: Vector of aleatory (random) variables, length `d_u`
- θ: Vector of epistemic (design) variables, length `d_θ`
- Total input dimension: d = d_u + d_θ
=#

struct CABOProblem
    d_u::Int                          # Number of aleatory variables
    d_θ::Int                          # Number of epistemic variables
    u_dist::MvNormal                  # Joint distribution of aleatory vars
    θ_bounds::Vector{Tuple{Float64,Float64}}  # Bounds for each θ
    model::Function                   # Expensive model: (u::Vector, θ::Vector) -> scalar
    noise_var::Float64
end

function CABOProblem(;
    d_u::Int,
    d_θ::Int,
    u_dist::MvNormal = MvNormal(zeros(d_u), I),
    θ_bounds::Vector{Tuple{Float64,Float64}} = [(0.0, 1.0) for _ in 1:d_θ],
    model::Function,
    noise_var::Float64 = 1e-6
)
    return CABOProblem(d_u, d_θ, u_dist, θ_bounds, model, noise_var)
end

mutable struct CABOState
    U::Vector{Vector{Float64}}   # Aleatory samples (each is d_u-dimensional)
    Θ::Vector{Vector{Float64}}   # Epistemic samples (each is d_θ-dimensional)
    Y::Vector{Float64}           # Model outputs
    is_initial::Vector{Bool}     # Flag per sample: true => initial design, false => adaptive
    gp_prior::GP
    gp_model::Any                # Fitted GP model (may be `nothing` until fitted)
end

function CABOState(prob::CABOProblem)
    # Build tensor product kernel: one kernel per dimension
    # First d_u kernels for aleatory, then d_θ kernels for epistemic
    d = prob.d_u + prob.d_θ
    
    # Use ARD (Automatic Relevance Determination) kernel for flexibility
    kernels = [SqExponentialKernel() for _ in 1:d]
    k = reduce(⊗, kernels)
    
    return CABOState(
        Vector{Float64}[],
        Vector{Float64}[],
        Float64[],
        Bool[],
        GP(k),
        nothing
    )
end

function add_sample!(state::CABOState, prob::CABOProblem, u::Vector{Float64}, θ::Vector{Float64}; initial::Bool=true)
    push!(state.U, u)
    push!(state.Θ, θ)
    push!(state.Y, prob.model(u, θ))
    push!(state.is_initial, initial)
end


function build_input_dataframe(U::Vector{Vector{Float64}}, Θ::Vector{Vector{Float64}})
    # combine aleatory u and epistemic theta into a DataFrame with columns :x1, :x2, ...
    n = length(U)
    if n == 0
        return DataFrame()
    end
    d = length(U[1]) + length(Θ[1])
    cols = [Vector{Float64}(undef, n) for _ in 1:d]
    for i in 1:n
        xi = vcat(U[i], Θ[i])
        for j in 1:d
            cols[j][i] = xi[j]
        end
    end
    df = DataFrame()
    for j in 1:d
        df[!, Symbol("x$j")] = cols[j]
    end
    # Y will be filled by caller if available
    return df
end
function joint_posterior(state::CABOState, prob::CABOProblem)
    # build DataFrame from existing samples in state
    df = build_input_dataframe(state.U, state.Θ)
    if isempty(df)
        # nothing to train on yet
        return nothing
    end
    # attach observed outputs
    df[!, :y] = state.Y

    # build a simple GP prior (zero mean + SE kernel). Use provided noise if available.
    gp_prior = with_gaussian_noise(GP(0.0, SqExponentialKernel()), prob.noise_var)

    # fit using the GaussianProcess constructor (it will optimize hyperparameters by default)
    gp_model = GaussianProcess(gp_prior, df, :y)

    # store fitted model into state so marginal_stats and evaluate use same model
    state.gp_model = gp_model

    return gp_model
end

# function simple_joint_posterior(state::CABOState, prob::CABOProblem)
#     X = build_input_matrix(state.U, state.Θ)
#     fx = state.gp_prior(X, prob.noise_var)
#     return posterior(fx, state.Y)
# end

# Nu: number of aleatory samples for marginalization not sure what to choose here

function marginal_stats(p_gp, prob::CABOProblem, θ::Vector{Float64}; Nu::Int=200)
    # p_gp is expected to be a models/gp GaussianProcess object (as returned by joint_posterior)
    # create Nu rows with u samples combined with the provided θ
    d_u = prob.d_u
    d_θ = prob.d_θ
    d = d_u + d_θ

    df = DataFrame()
    for j in 1:d
        df[!, Symbol("x$j")] = Vector{Float64}(undef, Nu)
    end

    us = [rand(prob.u_dist) for _ in 1:Nu]
    for i in 1:Nu
        xi = vcat(us[i], θ)
        for j in 1:d
            df[i, Symbol("x$j")] = xi[j]
        end
    end

    # evaluate GP predictive mean & variance at these Nu points
    evaluate!(p_gp, df; mode=:mean_and_var)

    μs = df[!, Symbol(string(p_gp.output, "_mean"))]
    σ2s = df[!, Symbol(string(p_gp.output, "_var"))]

    μm = mean(μs)
    σm2 = mean(σ2s) + var(μs)
    return μm, sqrt(σm2)
end

φ(z) = pdf(Normal(), z)
Φ(z) = cdf(Normal(), z)


function select_theta(p_gp, prob::CABOProblem, state::CABOState; minimize::Bool=true)
    lb = [b[1] for b in prob.θ_bounds]
    ub = [b[2] for b in prob.θ_bounds]
    bounds = boxconstraints(lb=lb, ub=ub)

    α = 1.0

    if isempty(state.Θ)
        return [rand() * (ub[i] - lb[i]) + lb[i] for i in 1:prob.d_θ]
    end

    # compute LCB/UCB over observed theta (as in the paper / Huang et al.)
    objective_vals = Float64[]
    for θ_obs in state.Θ
        μm, σm = marginal_stats(p_gp, prob, θ_obs)
        if minimize
            push!(objective_vals, μm + α * σm)  # Lower Confidence Bound
        else
            push!(objective_vals, μm - α * σm)  # Upper Confidence Bound
        end
    end

    idx_star = minimize ? argmin(objective_vals) : argmax(objective_vals)
    θ_star = state.Θ[idx_star]
    μm_star = marginal_stats(p_gp, prob, θ_star)[1]

    # AEI objective (negated for minimization in PSO)
    function neg_AEI(θ::Vector{Float64})
        μθ, σθ = marginal_stats(p_gp, prob, θ; Nu=300)
        if σθ < 1e-12
            return 0.0
        end
        if minimize
            z = (μm_star - μθ) / σθ
            aei = (μm_star - μθ) * Φ(z) + σθ * φ(z)
        else
            z = (μθ - μm_star) / σθ
            aei = (μθ - μm_star) * Φ(z) + σθ * φ(z)
        end
        return -aei
    end

    result = Metaheuristics.optimize(neg_AEI, bounds, PSO(N=80, C1=2.0, C2=2.0, ω=0.7))
    return minimizer(result)
end

function PVC(u::Vector{Float64}, θp::Vector{Float64}, p_gp, prob::CABOProblem)
    # Build a single-row DataFrame for the combined input and use the repo's evaluate! API
    x = vcat(u, θp)
    d = length(x)
    df = DataFrame()
    for j in 1:d
        df[!, Symbol("x$j")] = [x[j]]
    end

    # Evaluate predictive variance at this single input ##### Note that this is a approximation of the PVC 
    evaluate!(p_gp, df; mode=:var)
    σ2 = df[!, Symbol(string(p_gp.output, "_var"))][1]
    return pdf(prob.u_dist, u) * σ2
end

function select_u(p_gp, prob::CABOProblem, θp::Vector{Float64})
    # Define bounds for u (±3σ from the aleatory distribution)
    σs = sqrt.(diag(prob.u_dist.Σ))
    μs = prob.u_dist.μ
    lb = μs .- 3 .* σs
    ub = μs .+ 3 .* σs
    bounds = boxconstraints(lb=lb, ub=ub)
    
    # Objective: negative PVC (since PSO minimizes)
    function neg_pvc(u)
        return -PVC(u, θp, p_gp, prob)
    end
    
    # Run PSO to maximize PVC
    result = Metaheuristics.optimize(neg_pvc, bounds, PSO(N=20, C1=2.0, C2=2.0, ω=0.7))
    return minimizer(result)
end

function run_cabo!(state::CABOState, prob::CABOProblem; 
                   n_init::Int=5, n_iter::Int=20, minimize::Bool=true)
    
    # Initial design
    for _ in 1:n_init
        u = rand(prob.u_dist)
        θ = [rand() * (b[2] - b[1]) + b[1] for b in prob.θ_bounds]
        add_sample!(state, prob, u, θ; initial=true)
    end
    
    println("Initial design complete with $(n_init) samples")
    println(minimize ? "Searching for MINIMUM (mL)..." : "Searching for MAXIMUM (mU)...")
    
    for iter in 1:n_iter
        println("Iteration $iter / $n_iter")
        
        p_gp = joint_posterior(state, prob)
        
        # Select epistemic point
        θp = select_theta(p_gp, prob, state; minimize=minimize)
        
        # Select aleatory point
        up = select_u(p_gp, prob, θp)
        
    add_sample!(state, prob, up, θp; initial=false)
        
        println("  θ = $θp, u = $up, y = $(state.Y[end])")
    end
    
    return state
end

# ============== Example: G-Function from Paper ==============

# G-function parameters
const α_g = [2.0 3.0 1.0 4.0;
             3.0 2.0 4.0 1.0]

const β_g = [-0.5 0.5 -0.5 0.5;
             -0.5 -0.5 0.5 0.5]

const c_g = [1.0, -1.5, -1.5, 2.0]

"""
G-function: g(x1, x2) = Σᵢ cᵢ exp(-αᵢ₁(x1-βᵢ₁)² - αᵢ₂(x2-βᵢ₂)²)
"""
function g_function(x1::Float64, x2::Float64)
    result = 0.0
    for i in 1:4
        result += c_g[i] * exp(-α_g[1,i] * (x1 - β_g[1,i])^2 - α_g[2,i] * (x2 - β_g[2,i])^2)
    end
    return result
end

# ============== Case 1: Imprecise Means Only ==============
# x1 ~ N(θ1, 0.1²), x2 ~ N(θ2, 0.1²)
# θ1, θ2 ∈ [-1.5, 1.5]

function case1_model(u::Vector{Float64}, θ::Vector{Float64})
    # u = [u1, u2] are standard normal samples
    # θ = [θ1, θ2] are the imprecise means
    σ = 0.1
    x1 = θ[1] + σ * u[1]  # x1 ~ N(θ1, 0.1²)
    x2 = θ[2] + σ * u[2]  # x2 ~ N(θ2, 0.1²)
    return g_function(x1, x2)
end

println("="^50)
println("Case 1: Imprecise Means Only")
println("x1 ~ N(θ1, 0.1²), x2 ~ N(θ2, 0.1²)")
println("θ1, θ2 ∈ [-1.5, 1.5]")
println("="^50)

prob_case1 = CABOProblem(
    d_u = 2,
    d_θ = 2,
    u_dist = MvNormal(zeros(2), I),  # Standard normal for u
    θ_bounds = [(-1.5, 1.5), (-1.5, 1.5)],
    model = case1_model,
    noise_var = 1e-6
)


# Run for MINIMUM
state_case1_min = CABOState(prob_case1)
run_cabo!(state_case1_min, prob_case1; n_init=15, n_iter=15, minimize=true)
mL = minimum(state_case1_min.Y)

# Run for MAXIMUM  
state_case1_max = CABOState(prob_case1)
run_cabo!(state_case1_max, prob_case1; n_init=15, n_iter=15, minimize=false)
mU = maximum(state_case1_max.Y)

println("\nCase 1 Final Results:")
println("Estimated bounds: [mL, mU] = [$mL, $mU]")
println("Total samples: ", length(state_case1_min.Y) + length(state_case1_max.Y))

# # ============== Case 2: Imprecise Means and STDs ==============
# # x1 ~ N(θ1, θ3²), x2 ~ N(θ2, θ4²)
# # θ1, θ2 ∈ [-1.5, 1.5], θ3, θ4 ∈ [0.05, 0.2]

# function case2_model(u::Vector{Float64}, θ::Vector{Float64})
#     # u = [u1, u2] are standard normal samples
#     # θ = [θ1, θ2, θ3, θ4] where θ1,θ2 are means, θ3,θ4 are STDs
#     x1 = θ[1] + θ[3] * u[1]  # x1 ~ N(θ1, θ3²)
#     x2 = θ[2] + θ[4] * u[2]  # x2 ~ N(θ2, θ4²)
#     return g_function(x1, x2)
# end

# println("\n" * "="^50)
# println("Case 2: Imprecise Means and STDs")
# println("x1 ~ N(θ1, θ3²), x2 ~ N(θ2, θ4²)")
# println("θ1, θ2 ∈ [-1.5, 1.5], θ3, θ4 ∈ [0.05, 0.2]")
# println("="^50)

# prob_case2 = CABOProblem(
#     d_u = 2,
#     d_θ = 4,
#     u_dist = MvNormal(zeros(2), I),  # Standard normal for u
#     θ_bounds = [(-1.5, 1.5), (-1.5, 1.5), (0.05, 0.2), (0.05, 0.2)],
#     model = case2_model,
#     noise_var = 1e-6
# )

# state_case2 = CABOState(prob_case2)
# run_cabo!(state_case2, prob_case2; n_init=20, n_iter=80, n_θ_candidates=5, n_u_candidates=10)

# println("\nCase 2 Results:")
# println("Number of samples: ", length(state_case2.Y))
# println("Estimated mL (min): ", minimum(state_case2.Y))
# println("Estimated mU (max): ", maximum(state_case2.Y))

# ============== Visualization ==============

# Plot the G-function surface
x_range = range(-2, 2; length=100)
z_surface = [g_function(x1, x2) for x2 in x_range, x1 in x_range]

# Plot Case 1 samples in θ-space: combined view for MIN and MAX runs (CairoMakie)

# Prepare overlay data (from Plots.jl section)
θ1_min_samples = [θ[1] for θ in state_case1_min.Θ]
θ2_min_samples = [θ[2] for θ in state_case1_min.Θ]
y_min_samples  = state_case1_min.Y
isinit_min     = state_case1_min.is_initial

θ1_max_samples = [θ[1] for θ in state_case1_max.Θ]
θ2_max_samples = [θ[2] for θ in state_case1_max.Θ]
y_max_samples  = state_case1_max.Y
isinit_max     = state_case1_max.is_initial

# start CairoMakie figure
fig_g = CairoMakie.Figure(resolution=(900,700))
axg = CairoMakie.Axis(fig_g[1,1]; xlabel="x₁", ylabel="x₂", title="G-function Surface")

# heatmap: note z_surface is indexed [y, x] (rows: x2, cols: x1)
    # permute dimensions so columns correspond to x (θ₁) and rows to y (θ₂)
    hm_g = CairoMakie.heatmap!(axg, x_range, x_range, permutedims(z_surface); colormap=:viridis)
    try
        CairoMakie.Colorbar(fig_g[:, end+1], hm_g)
    catch e
        @warn "Could not add Colorbar to G-function figure: $e"
    end

# Overlay points: compute groups
min_init_x = [θ1_min_samples[i] for i in 1:length(θ1_min_samples) if isinit_min[i]]
min_init_y = [θ2_min_samples[i] for i in 1:length(θ2_min_samples) if isinit_min[i]]
min_init_z = [y_min_samples[i] for i in 1:length(y_min_samples) if isinit_min[i]]

min_added_x = [θ1_min_samples[i] for i in 1:length(θ1_min_samples) if !isinit_min[i]]
min_added_y = [θ2_min_samples[i] for i in 1:length(θ2_min_samples) if !isinit_min[i]]
min_added_z = [y_min_samples[i] for i in 1:length(y_min_samples) if !isinit_min[i]]

max_init_x = [θ1_max_samples[i] for i in 1:length(θ1_max_samples) if isinit_max[i]]
max_init_y = [θ2_max_samples[i] for i in 1:length(θ2_max_samples) if isinit_max[i]]
max_init_z = [y_max_samples[i] for i in 1:length(y_max_samples) if isinit_max[i]]

max_added_x = [θ1_max_samples[i] for i in 1:length(θ1_max_samples) if !isinit_max[i]]
max_added_y = [θ2_max_samples[i] for i in 1:length(θ2_max_samples) if !isinit_max[i]]
max_added_z = [y_max_samples[i] for i in 1:length(y_max_samples) if !isinit_max[i]]

if !isempty(min_init_x)
    CairoMakie.scatter!(axg, min_init_x, min_init_y; color=min_init_z, markersize=10, marker=:circle, strokewidth=0.6)
end

if !isempty(min_added_x)
    CairoMakie.scatter!(axg, min_added_x, min_added_y; color=:blue, markersize=18, marker=:star5)
end

if !isempty(max_init_x)
    CairoMakie.scatter!(axg, max_init_x, max_init_y; color=:red, markersize=10, marker=:rect)
end

if !isempty(max_added_x)
    CairoMakie.scatter!(axg, max_added_x, max_added_y; color=:red, markersize=16, marker=:diamond)
end

# Mark final extremes
idx_min = argmin(state_case1_min.Y)
idx_max = argmax(state_case1_max.Y)
CairoMakie.scatter!(axg, [θ1_min_samples[idx_min]], [θ2_min_samples[idx_min]]; color=:navy, markersize=30, marker=:hexagon)
CairoMakie.scatter!(axg, [θ1_max_samples[idx_max]], [θ2_max_samples[idx_max]]; color=:darkred, markersize=30, marker=:hexagon)

display(fig_g)

# function visualize_gpr_case1()
#     println("\n" * "="^50)
#     println("GPR Visualization with 50 Training Points")
#     println("="^50)
    
#     # Create problem
#     prob = CABOProblem(
#         d_u = 2,
#         d_θ = 2,
#         u_dist = MvNormal(zeros(2), I),
#         θ_bounds = [(-1.5, 1.5), (-1.5, 1.5)],
#         model = case1_model,
#         noise_var = 1e-6
#     )
    
#     # Generate 50 random training points
#     state = CABOState(prob)
#     for _ in 1:500
#         u = rand(prob.u_dist)
#         θ = [rand() * 3.0 - 1.5, rand() * 3.0 - 1.5]  # Random θ ∈ [-1.5, 1.5]²
#         add_sample!(state, prob, u, θ)
#     end
    
#     println("Generated 50 training points")
#     println("Y range: [$(minimum(state.Y)), $(maximum(state.Y))]")
    
#     # Train GPR
#     p_gp = joint_posterior(state, prob)
    
#     # Create grid for prediction in θ-space
#     θ1_range = range(-1.5, 1.5; length=30)
#     θ2_range = range(-1.5, 1.5; length=30)
    
#     # Compute marginal mean and std for each θ
#     μ_grid = zeros(length(θ2_range), length(θ1_range))
#     σ_grid = zeros(length(θ2_range), length(θ1_range))
    
#     println("Computing marginal statistics on grid...")
#     for (i, θ2) in enumerate(θ2_range)
#         for (j, θ1) in enumerate(θ1_range)
#             θ = [θ1, θ2]
#             μ, σ = marginal_stats(p_gp, prob, θ; Nu=200)
#             μ_grid[i, j] = μ
#             σ_grid[i, j] = σ
#         end
#     end
    
#     # Compute true marginal mean (analytical via Monte Carlo)
#     println("Computing true marginal mean via Monte Carlo...")
#     μ_true_grid = zeros(length(θ2_range), length(θ1_range))
#     for (i, θ2) in enumerate(θ2_range)
#         for (j, θ1) in enumerate(θ1_range)
#             θ = [θ1, θ2]
#             # Monte Carlo estimate of E[g(θ + 0.1*u)]
#             samples = [case1_model(rand(prob.u_dist), θ) for _ in 1:1000]
#             μ_true_grid[i, j] = mean(samples)
#         end
#     end
    
#     # Plot 1: GPR mean prediction
#     p1 = heatmap(θ1_range, θ2_range, μ_grid,
#         xlabel="θ₁", ylabel="θ₂", 
#         title="GPR Mean μₘ(θ)",
#         color=:viridis, clim=(-2, 2))
    
#     # Overlay training points
#     θ1_train = [θ[1] for θ in state.Θ]
#     θ2_train = [θ[2] for θ in state.Θ]
#     scatter!(p1, θ1_train, θ2_train, 
#         color=:white, markersize=2, markerstrokewidth=0.5,
#         markerstrokecolor=:black, label="Training points")
    
#     # Plot 2: GPR uncertainty
#     p2 = heatmap(θ1_range, θ2_range, σ_grid,
#         xlabel="θ₁", ylabel="θ₂", 
#         title="GPR Std σₘ(θ)",
#         color=:plasma)
#     scatter!(p2, θ1_train, θ2_train, 
#         color=:white, markersize=2, markerstrokewidth=0.5,
#         markerstrokecolor=:black, label="Training points")
    
#     # Plot 3: True marginal mean
#     p3 = heatmap(θ1_range, θ2_range, μ_true_grid,
#         xlabel="θ₁", ylabel="θ₂", 
#         title="True E[g(θ)] (MC)",
#         color=:viridis, clim=(-2, 2))
    
#     # Plot 4: Absolute error
#     error_grid = abs.(μ_grid .- μ_true_grid)
#     p4 = heatmap(θ1_range, θ2_range, error_grid,
#         xlabel="θ₁", ylabel="θ₂", 
#         title="Absolute Error |μₘ - True|",
#         color=:reds)
#     scatter!(p4, θ1_train, θ2_train, 
#         color=:white, markersize=2, markerstrokewidth=0.5,
#         markerstrokecolor=:black, label="Training points")
    
#     # Combined plot
#     plot(p1, p2, p3, p4, layout=(2,2), size=(1000, 900))
    
#     # Print statistics
#     println("\nGPR Statistics:")
#     println("  Mean prediction range: [$(minimum(μ_grid)), $(maximum(μ_grid))]")
#     println("  Uncertainty range: [$(minimum(σ_grid)), $(maximum(σ_grid))]")
#     println("  True mean range: [$(minimum(μ_true_grid)), $(maximum(μ_true_grid))]")
#     println("  Max absolute error: $(maximum(error_grid))")
#     println("  Mean absolute error: $(mean(error_grid))")
    
#     return plot(p1, p2, p3, p4, layout=(2,2), size=(1000, 900))
# end

# Run the visualization
# visualize_gpr_case1()


"""
    plot_init_gp_and_aei(prob::CABOProblem; n_init=15, Nu=300, grid_n=50, minimize=true)

Quick helper that
 - generates `n_init` initial samples for `prob`,
 - fits the repository `GaussianProcess` on those samples,
 - computes the marginal predictive mean μ_m(θ) and std σ_m(θ) over `Nu` aleatory draws on a 2D θ-grid,
 - computes the AEI surface over the same grid (anchored at the best initial incumbent),
 - and returns a 1x3 plot: [μ_m heatmap + init points, σ_m heatmap, AEI heatmap].

This helper currently only supports d_θ == 2 (visual grid). Use small `grid_n` for speed.
"""
function plot_init_gp_and_aei(prob::CABOProblem; n_init::Int=35, Nu::Int=300, grid_n::Int=50, minimize::Bool=true)
    if prob.d_θ != 2
        error("plot_init_gp_and_aei currently supports only d_θ == 2")
    end

    state = CABOState(prob)
    for _ in 1:n_init
        u = rand(prob.u_dist)
        θ = [rand() * (b[2] - b[1]) + b[1] for b in prob.θ_bounds]
        add_sample!(state, prob, u, θ; initial=true)
    end

    # Fit GP on the initial design
    p_gp = joint_posterior(state, prob)

    # Build θ grid
    lb = [b[1] for b in prob.θ_bounds]
    ub = [b[2] for b in prob.θ_bounds]
    θ1_range = range(lb[1], ub[1]; length=grid_n)
    θ2_range = range(lb[2], ub[2]; length=grid_n)

    μ_grid = zeros(grid_n, grid_n)
    σ_grid = zeros(grid_n, grid_n)
    aei_grid = zeros(grid_n, grid_n)

    # keep copies of the initial sample locations/values so we can plot before/after
    θ_init_list = deepcopy(state.Θ)
    y_init_list = deepcopy(state.Y)

    # incumbent value from initial samples (marginalized)
    μ_inits = Float64[]
    for θ0 in state.Θ
        μ0, _ = marginal_stats(p_gp, prob, θ0; Nu=Nu)
        push!(μ_inits, μ0)
    end
    μm_star = minimize ? minimum(μ_inits) : maximum(μ_inits)

    for (i, θ2) in enumerate(θ2_range)
        for (j, θ1) in enumerate(θ1_range)
            θ = [θ1, θ2]
            μ, σ = marginal_stats(p_gp, prob, θ; Nu=Nu)
            μ_grid[i, j] = μ
            σ_grid[i, j] = σ

            if σ < 1e-12
                aei = 0.0
            else
                if minimize
                    z = (μm_star - μ) / σ
                    aei = (μm_star - μ) * Φ(z) + σ * φ(z)
                else
                    z = (μ - μm_star) / σ
                    aei = (μ - μm_star) * Φ(z) + σ * φ(z)
                end
            end
            aei_grid[i, j] = aei
        end
    end

    # --- compute first new sample (AEI-selected) and add it to state ---
    θ_new = select_theta(p_gp, prob, state; minimize=minimize)
    u_new = select_u(p_gp, prob, θ_new)
    add_sample!(state, prob, u_new, θ_new; initial=false)
    # retrain GP on augmented data
    p_gp2 = joint_posterior(state, prob)

    # prepare grids for after-first-sample
    μ_grid2 = zeros(grid_n, grid_n)
    σ_grid2 = zeros(grid_n, grid_n)
    aei_grid2 = zeros(grid_n, grid_n)

    # recompute incumbent for AEI anchoring after adding the new sample
    μ_inits2 = Float64[]
    for θ0 in state.Θ
        μ0, _ = marginal_stats(p_gp2, prob, θ0; Nu=Nu)
        push!(μ_inits2, μ0)
    end
    μm_star2 = minimize ? minimum(μ_inits2) : maximum(μ_inits2)

    for (i, θ2) in enumerate(θ2_range)
        for (j, θ1) in enumerate(θ1_range)
            θ = [θ1, θ2]
            μ, σ = marginal_stats(p_gp2, prob, θ; Nu=Nu)
            μ_grid2[i, j] = μ
            σ_grid2[i, j] = σ

            if σ < 1e-12
                aei = 0.0
            else
                if minimize
                    z = (μm_star2 - μ) / σ
                    aei = (μm_star2 - μ) * Φ(z) + σ * φ(z)
                else
                    z = (μ - μm_star2) / σ
                    aei = (μ - μm_star2) * Φ(z) + σ * φ(z)
                end
            end
            aei_grid2[i, j] = aei
        end
    end

    # Prepare initial sample scatter overlays (from the state prior to adding the new sample)
    θ1_init = [θ[1] for θ in θ_init_list]
    θ2_init = [θ[2] for θ in θ_init_list]
    y_init = y_init_list

    # Ensure consistent color scales between the first and second rows
    μmin = min(minimum(μ_grid), minimum(μ_grid2))
    μmax = max(maximum(μ_grid), maximum(μ_grid2))
    σmin = min(minimum(σ_grid), minimum(σ_grid2))
    σmax = max(maximum(σ_grid), maximum(σ_grid2))
    aeimin = min(minimum(aei_grid), minimum(aei_grid2))
    aeimax = max(maximum(aei_grid), maximum(aei_grid2))

    # Use CairoMakie for prettier, high-quality heatmaps and overlays
    θ1_vals = collect(θ1_range)
    θ2_vals = collect(θ2_range)

    # new sample is the last element in state.Θ / state.Y
    θ_new_coords = state.Θ[end]
    y_new = state.Y[end]

    fig = CairoMakie.Figure(resolution = (1400, 800))

    ax11 = CairoMakie.Axis(fig[1,1]; xlabel = "θ₁", ylabel = "θ₂", title = "Marginal mean μₘ(θ) — initial")
    hm11 = CairoMakie.heatmap!(ax11, θ1_vals, θ2_vals, permutedims(μ_grid); colormap = :viridis, colorrange = (μmin, μmax))
    CairoMakie.scatter!(ax11, θ1_init, θ2_init; color = y_init, markersize = 12, strokewidth=0.8)
    ax12 = CairoMakie.Axis(fig[1,3]; xlabel = "θ₁", ylabel = "θ₂", title = "Marginal std σₘ(θ) — initial")
    hm12 = CairoMakie.heatmap!(ax12, θ1_vals, θ2_vals, permutedims(σ_grid); colormap = :plasma, colorrange = (σmin, σmax))
    CairoMakie.scatter!(ax12, θ1_init, θ2_init; color = :white, markersize = 10, strokewidth=0.6)

    ax13 = CairoMakie.Axis(fig[1,5]; xlabel = "θ₁", ylabel = "θ₂", title = "AEI(θ) — initial")
    hm13 = CairoMakie.heatmap!(ax13, θ1_vals, θ2_vals, permutedims(aei_grid); colormap = :magma, colorrange = (aeimin, aeimax))
    CairoMakie.scatter!(ax13, θ1_init, θ2_init; color = :white, markersize = 10, strokewidth=0.6)

    # Second row: after adding first new sample
    ax21 = CairoMakie.Axis(fig[2,1]; xlabel = "θ₁", ylabel = "θ₂", title = "Marginal mean μₘ(θ) — after 1st added")
    hm21 = CairoMakie.heatmap!(ax21, θ1_vals, θ2_vals, permutedims(μ_grid2); colormap = :viridis, colorrange = (μmin, μmax))
    CairoMakie.scatter!(ax21, θ1_init, θ2_init; color = (:white), markersize = 10, alpha = 0.6, strokewidth=0.6)
    CairoMakie.scatter!(ax21, [θ_new_coords[1]], [θ_new_coords[2]]; color = y_new, markersize = 22, marker = :star5)

    ax22 = CairoMakie.Axis(fig[2,3]; xlabel = "θ₁", ylabel = "θ₂", title = "Marginal std σₘ(θ) — after 1st added")
    hm22 = CairoMakie.heatmap!(ax22, θ1_vals, θ2_vals, permutedims(σ_grid2); colormap = :plasma, colorrange = (σmin, σmax))
    CairoMakie.scatter!(ax22, θ1_init, θ2_init; color = (:white), markersize = 10, alpha = 0.6, strokewidth=0.6)
    CairoMakie.scatter!(ax22, [θ_new_coords[1]], [θ_new_coords[2]]; color = :black, markersize = 18, marker = :star5)

    ax23 = CairoMakie.Axis(fig[2,5]; xlabel = "θ₁", ylabel = "θ₂", title = "AEI(θ) — after 1st added")
    hm23 = CairoMakie.heatmap!(ax23, θ1_vals, θ2_vals, permutedims(aei_grid2); colormap = :magma, colorrange = (aeimin, aeimax))
    CairoMakie.scatter!(ax23, θ1_init, θ2_init; color = (:white), markersize = 10, alpha = 0.6, strokewidth=0.6)
    CairoMakie.scatter!(ax23, [θ_new_coords[1]], [θ_new_coords[2]]; color = :black, markersize = 18, marker = :star5)

    # Add one colorbar per column (spanning both rows) to preserve layout
    try
        CairoMakie.Colorbar(fig[1:2, 2], hm11)
    catch e
        @warn "Could not add Colorbar for column 1: $e"
    end
    try
        CairoMakie.Colorbar(fig[1:2, 4], hm12)
    catch e
        @warn "Could not add Colorbar for column 2: $e"
    end
    try
        CairoMakie.Colorbar(fig[1:2, 6], hm13)
    catch e
        @warn "Could not add Colorbar for column 3: $e"
    end

    fig
    CairoMakie.save("graphic/AEI_1_iteration.png", fig)
end


plot_init_gp_and_aei(prob_case1)
