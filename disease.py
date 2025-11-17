import sys
import os
import random as rd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from collections import deque

LATTICE_SIZE = 25                     
P = 0.4 + (7006 / 50000)              
SIMULATIONS = 100                     
TRANSMISSION_PROB = 0.5              # default beta used for single-run examples
DIM_DEFAULT = 3                      
CLUSTER_COUNT = 1                     # number of clusters when clustered=True

# return neighbor coordinate offsets depending on dimension
def _neighbors_offsets(dim):
    if dim == 2:
        return [(1,0),(-1,0),(0,1),(0,-1)]
    else:
        return [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]

def create_lattice(p_immunized=P, dim=DIM_DEFAULT, clustered=False, cluster_count=CLUSTER_COUNT):
    rng = np.random
    total = LATTICE_SIZE ** dim 
    num_immunized = int(round(p_immunized * total))  # number of immune individuals
    flat = np.zeros(total)  # start with all cells susceptible (0)

    if not clustered:
        if num_immunized > 0:
            # randomly choose which cells are immunized
            indices = rng.choice(total, num_immunized, replace=False)
            flat[indices] = 1

    else:
        # grow clusters until we reach num_immunized
        shaped = (LATTICE_SIZE,) * dim # shape tuple 
        neigh = _neighbors_offsets(dim) 
        filled = 0
        attempts = 0

        # We use multiple seeds if cluster_count > 1 ensure we dons infinite loop
        while filled < num_immunized and attempts < num_immunized * 10:
            attempts += 1

            seed_idx = rng.randint(total)
            if flat[seed_idx] == 1:
                continue  # already immunized as part of earlier cluster

            # breadth-first queue of flat indices for cluster growth
            q = deque([seed_idx])
            if flat[seed_idx] == 0:
                flat[seed_idx] = 1
                filled += 1

            # Expand until this cluster is large enough or we hit the global target
            while q and filled < num_immunized:
                pos_idx = q.popleft()
                pos = np.unravel_index(pos_idx, shaped)  # convert flat index to coordinate tuple
                # explore neighbors
                if dim == 2:
                    x, y = pos
                    for dx, dy in neigh:
                        nx, ny = x + dx, y + dy
                        # check bounds before accessing
                        if 0 <= nx < shaped[0] and 0 <= ny < shaped[1]:
                            n_idx = np.ravel_multi_index((nx, ny), shaped)  # flatten back to single
                            if flat[n_idx] == 0:
                                flat[n_idx] = 1
                                q.append(n_idx)
                                filled += 1
                                if filled >= num_immunized:
                                    break
                else:
                    x, y, z = pos
                    for dx, dy, dz in neigh:
                        nx, ny, nz = x + dx, y + dy, z + dz
                        if 0 <= nx < shaped[0] and 0 <= ny < shaped[1] and 0 <= nz < shaped[2]:
                            n_idx = np.ravel_multi_index((nx, ny, nz), shaped)
                            if flat[n_idx] == 0:
                                flat[n_idx] = 1
                                q.append(n_idx)
                                filled += 1
                                if filled >= num_immunized:
                                    break

            #prevent endless attempts when cluster growth is stuck
            if attempts >= cluster_count and filled < num_immunized and cluster_count == 1:
                continue

        # If a tiny rounding mismatch leaves us less, fill remaining randomly
        if filled < num_immunized:
            remaining = np.where(flat == 0)[0]
            need = num_immunized - filled
            if need > 0 and remaining.size > 0:
                chosen = rng.choice(remaining, min(need, remaining.size), replace=False)
                flat[chosen] = 1
                filled += len(chosen)

    # reshape flat into lattice shape
    if dim == 2:
        return flat.reshape((LATTICE_SIZE, LATTICE_SIZE))
    else:
        return flat.reshape((LATTICE_SIZE, LATTICE_SIZE, LATTICE_SIZE))

def spread_disease(lattice, beta=TRANSMISSION_PROB):
    # randomly choose an initial infected (2) site among susceptible (0)
    susceptible = np.argwhere(lattice == 0) 
    if susceptible.size == 0:
        return  # no susceptible to infect
    seed_idx = np.random.randint(len(susceptible))
    start = tuple(susceptible[seed_idx])
    lattice[start] = 2  
    q = deque([start])
    neigh = _neighbors_offsets(lattice.ndim)
    shape = lattice.shape

    # Breath-style infection spread
    while q:
        pos = q.popleft()
        if lattice.ndim == 2:
            x, y = pos
            for dx, dy in neigh:
                nx, ny = x + dx, y + dy
                if 0 <= nx < shape[0] and 0 <= ny < shape[1]:
                    # only spread to susceptible cells with probability beta
                    if lattice[nx, ny] == 0 and np.random.random() < beta:
                        lattice[nx, ny] = 2
                        q.append((nx, ny))
        else:
            x, y, z = pos
            for dx, dy, dz in neigh:
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]:
                    if lattice[nx, ny, nz] == 0 and np.random.random() < beta:
                        lattice[nx, ny, nz] = 2
                        q.append((nx, ny, nz))

def get_data(lattice):
    total = lattice.size
    # proportions of each category
    unimmunized = np.count_nonzero(lattice == 0) / total
    immunized = np.count_nonzero(lattice == 1) / total
    infected = np.count_nonzero(lattice == 2) / total
    return unimmunized, immunized, infected

def infection_spread_trials(beta=TRANSMISSION_PROB, p_immunized=P, sims=SIMULATIONS, dim=DIM_DEFAULT,
                    clustered=False, cluster_count=CLUSTER_COUNT, verbose=False, show_hist=False):
    rng = np.random
    infected_rates = np.empty(sims)

    # repeat many independent infection simulations
    for i in range(sims):
        lattice = create_lattice(p_immunized, dim=dim, clustered=clustered, cluster_count=cluster_count)
        spread_disease(lattice, beta=beta)
        _, _, infected = get_data(lattice)
        infected_rates[i] = infected
        if verbose and (i % max(1, sims//10) == 0):
            print(f"sim {i+1}/{sims} dim={dim} beta={beta:.3f} infected={infected:.4f}")

    #show histogram of infection outcomes
    if show_hist:
        mean_diseased = infected_rates.mean()
        plt.figure(figsize=(6,4))
        plt.hist(infected_rates, bins=20, alpha=0.9)
        plt.title(f"Distribution infected (dim={dim} beta={beta:.3f}, p={p_immunized:.3f}, clustered={clustered})")
        plt.xlabel("Fraction infected")
        plt.ylabel("Frequency")
        plt.axvline(mean_diseased, color='red', label=f"Mean = {mean_diseased:.3f}")
        plt.legend()
        plt.tight_layout()
        plt.show()
    return infected_rates

def sweep_transmission(betas=None, sims=SIMULATIONS, p_immunized=P, dim=DIM_DEFAULT,
                       clustered=False, cluster_count=CLUSTER_COUNT, verbose=False):

    if betas is None:
        betas = np.linspace(0.0, 1.0, 11)  # range of transmission probabilities
    means = []
    stds = []
    for b in betas:
        # run multiple trials per beta to get mean/std
        infected_rates = infection_spread_trials(beta=b, p_immunized=p_immunized, sims=sims,
                                        dim=dim, clustered=clustered, cluster_count=cluster_count, verbose=verbose)
        means.append(infected_rates.mean())
        stds.append(infected_rates.std())
        if verbose:
            print(f"dim={dim} clustered={clustered} beta={b:.3f} mean={means[-1]:.4f} std={stds[-1]:.4f}")

    # plot average outbreak size with error bars
    plt.figure(figsize=(7,5))
    plt.errorbar(betas, means, yerr=stds, marker='o', capsize=3, label=f"clustered={clustered}")
    plt.xlabel("Transmission probability (beta)")
    plt.ylabel(f"Mean fraction infected (dim={dim})")
    plt.title(f"Mean outbreak size vs beta (P={p_immunized:.3f}, L={LATTICE_SIZE}, dim={dim}, clustered={clustered})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    return np.array(betas), np.array(means), np.array(stds)

def compare_random_vs_clustered(betas=None, sims=SIMULATIONS, p_immunized=P, dim=DIM_DEFAULT, verbose=False):
    if betas is None:
        betas = np.linspace(0.0, 1.0, 11)

    # compare results for random and clustered immunization
    b, mean_random, std_random = sweep_transmission(betas=betas, sims=sims, p_immunized=p_immunized,
                                                    dim=dim, clustered=False, cluster_count=CLUSTER_COUNT, verbose=verbose)
    _, mean_clustered, std_clustered = sweep_transmission(betas=betas, sims=sims, p_immunized=p_immunized,
                                                          dim=dim, clustered=True, cluster_count=CLUSTER_COUNT, verbose=verbose)

    # overlay both on one plot
    plt.figure(figsize=(8,5))
    plt.errorbar(b, mean_random, yerr=std_random, marker='o', label='random immunization')
    plt.errorbar(b, mean_clustered, yerr=std_clustered, marker='s', label='clustered immunization')
    plt.xlabel("Transmission probability (beta)")
    plt.ylabel("Mean fraction infected")
    plt.title(f"Random vs Clustered immunization (dim={dim}, P={p_immunized:.3f})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # pick middle beta value as critical for histogram comparison
    critical_idx = len(b) // 2
    critical_beta = b[critical_idx]

    # sample distributions for both strategies at that beta
    dist_random = infection_spread_trials(beta=critical_beta, p_immunized=p_immunized, sims=sims, dim=dim, clustered=False, show_hist=False)
    dist_clustered = infection_spread_trials(beta=critical_beta, p_immunized=p_immunized, sims=sims, dim=dim, clustered=True, show_hist=False)

    # visualize histogram of outcomes
    plt.figure(figsize=(8,4))
    plt.hist(dist_random, bins=10, alpha=0.7, label='random')
    plt.hist(dist_clustered, bins=20, alpha=0.7, label='clustered')
    plt.title(f"Histogram of final infected fraction at beta={critical_beta:.3f} (dim={dim})")
    plt.xlabel("Fraction infected")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return {
        "betas": b,
        "mean_random": mean_random,
        "std_random": std_random,
        "mean_clustered": mean_clustered,
        "std_clustered": std_clustered,
        "critical_beta": critical_beta,
        "dist_random": dist_random,
        "dist_clustered": dist_clustered
    }

def visualize_lattice(lattice, title=None):
    # map states: 0=white (susceptible), 1=green (immune), 2=red (infected)
    cmap = mcolors.ListedColormap(['white', 'green', 'red'])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    if lattice.ndim == 2:
        plt.figure(figsize=(5,5))
        plt.imshow(lattice, origin='lower', norm=norm, cmap=cmap)
        plt.title(title or "Lattice (2D)")
        plt.axis('off')
        plt.show()
    else:
        # show a 2D cross-section of the 3D lattice
        z = lattice.shape[2] // 2
        slice2d = lattice[:, :, z]
        plt.figure(figsize=(5,5))
        plt.imshow(slice2d, origin='lower', norm=norm, cmap=cmap)
        plt.title(title or f"Lattice (3D) central z={z}")
        plt.axis('off')
        plt.show()

def plot_probability_large_outbreak(betas=None, sims=SIMULATIONS, p_immunized=P,
                                    dim=DIM_DEFAULT, clustered=False,
                                    large_threshold=0.3):
    if betas is None:
        betas = np.linspace(0.0, 1.0, 11)

    probs = []
    for b in betas:
        infected_rates = infection_spread_trials(beta=b, p_immunized=p_immunized,
                                                 sims=sims, dim=dim, clustered=clustered)
        # probability of infection fraction exceeding chosen threshold
        prob_large = np.mean(infected_rates > large_threshold)
        probs.append(prob_large)

    plt.figure(figsize=(7,5))
    plt.plot(betas, probs, marker='o')
    plt.title(f"Probability of Large Outbreak ≥ {large_threshold*100:.0f}%"
              f" (dim={dim}, clustered={clustered})")
    plt.xlabel("Transmission probability (beta)")
    plt.ylabel("Probability of large outbreak")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return np.array(betas), np.array(probs)

def plot_std_vs_beta(betas=None, sims=SIMULATIONS, p_immunized=P,
                     dim=DIM_DEFAULT, clustered=False):
    if betas is None:
        betas = np.linspace(0.0, 1.0, 11)

    stds = []
    for b in betas:
        infected_rates = infection_spread_trials(beta=b, p_immunized=p_immunized,
                                                 sims=sims, dim=dim, clustered=clustered)
        stds.append(infected_rates.std())

    # shows how outcome variability changes with beta
    plt.figure(figsize=(7,5))
    plt.plot(betas, stds, marker='o')
    plt.title(f"STD of Final Infected Fraction vs Beta (dim={dim}, clustered={clustered})")
    plt.xlabel("Transmission probability (beta)")
    plt.ylabel("Standard deviation of infected fraction")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return np.array(betas), np.array(stds)

def sweep_immunization(beta=TRANSMISSION_PROB, sims=SIMULATIONS,
                       Ps=None, dim=DIM_DEFAULT, clustered=False):
    if Ps is None:
        Ps = np.linspace(0.0, 0.9, 10)  # avoid full immunizations

    means = []
    for p in Ps:
        infected_rates = infection_spread_trials(beta=beta, p_immunized=p,
                                                 sims=sims, dim=dim, clustered=clustered)
        means.append(infected_rates.mean())

    # plot mean infection fraction vs immunization rate
    plt.figure(figsize=(7,5))
    plt.plot(Ps, means, marker='o', label=f"clustered={clustered}")
    plt.title(f"Mean Outbreak Size vs Immunization Level P (beta={beta:.2f}, dim={dim})")
    plt.xlabel("Immunized fraction P")
    plt.ylabel("Mean fraction infected")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return np.array(Ps), np.array(means)


def run_full_report(betas=None, sims=SIMULATIONS, p_immunized=P, dims=(2,3), cluster_count=CLUSTER_COUNT, verbose=False):

    if betas is None:
        betas = np.linspace(0.0, 1.0, 9)

    for dim in dims:
        print(f"\nRunning dimension: {dim}D")
        # perform comparison and show infection behaviour for both immunization modes
        compare_random_vs_clustered(betas=betas, sims=sims, p_immunized=p_immunized, dim=dim, verbose=verbose)

        # generate example lattice visualizations
        lattice_random = create_lattice(p_immunized, dim=dim, clustered=False, cluster_count=cluster_count)
        spread_disease(lattice_random, beta=TRANSMISSION_PROB)
        visualize_lattice(lattice_random, title=f"Example: Random immunization (dim={dim})")

        lattice_clustered = create_lattice(p_immunized, dim=dim, clustered=True, cluster_count=cluster_count)
        spread_disease(lattice_clustered, beta=TRANSMISSION_PROB)
        visualize_lattice(lattice_clustered, title=f"Example: Clustered immunization (dim={dim})")

def main():
    dims_to_run = (2, 3)
    betas = np.linspace(0.0, 1.0, 9)
    run_full_report(betas=betas, sims=SIMULATIONS, p_immunized=P, dims=dims_to_run, cluster_count=CLUSTER_COUNT, verbose=False)
    betas = np.linspace(0, 1, 11)

    # plot large outbreak probability curves for both immunization strategies
    plot_probability_large_outbreak(betas=betas, sims=100, clustered=False)
    plot_probability_large_outbreak(betas=betas, sims=100, clustered=True)

    # plot variability of outbreak size vs transmission rate
    plot_std_vs_beta(betas=betas, sims=100, clustered=False)
    plot_std_vs_beta(betas=betas, sims=100, clustered=True)

    # sweep over immunization levels at fixed beta values near critical thresholds
    beta_crit = 0.7
    sweep_immunization(beta=beta_crit, sims=100, clustered=False)
    beta_crit = 0.3
    sweep_immunization(beta=beta_crit, sims=100, clustered=True)

main()