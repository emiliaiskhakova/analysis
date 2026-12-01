import numpy as np


def differential_evolution_1d(f, bounds, pop_size=5, max_generations=1000, F=0.5, CR=0.4, tol=1e-6, true_mn=0):
    """
    Differential evolution algorithm for minimizing a function of one variable.

    Parameters:
    f (callable): Function to minimize.
    bounds (tuple): Lower and upper bounds of the search space.
    pop_size (int): Population size.
    max_generations (int): Maximum number of generations.
    F (float): Scaling factor.
    CR (float): Crossover probability.
    tol (float): Tolerance for convergence.

    Returns:
    tuple: The best solution found and the corresponding objective function value.
    """

    # Initialize the population
    pop = np.random.uniform(bounds[0], bounds[1], size=pop_size)
    # Evaluate the initial population
    fitness = np.array([f(x) for x in pop])

    # Record the best solution and its objective function value
    best_idx = np.argmin(fitness)
    best_sol = pop[best_idx]
    best_val = fitness[best_idx]

    # Main loop
    for i in range(max_generations):

        # Generate trial vectors
        trial_pop = np.zeros((pop_size,))
        for j in range(pop_size):
            # Select three distinct individuals at random
            a, b, c = np.random.choice(pop_size, size=3, replace=False)

            # Generate a trial vector using the current individual and the three selected individuals
            trial_pop[j] = pop[a] + F * (pop[b] - pop[c])

            # Ensure the trial vector is within the search space
            trial_pop[j] = np.clip(trial_pop[j], bounds[0], bounds[1])

        # Evaluate the trial vectors
        trial_fitness = np.array([f(x) for x in trial_pop])

        # Crossover
        crossover_mask = np.random.rand(pop_size) < CR
        trial_pop = np.where(crossover_mask, trial_pop, pop)
        trial_fitness = np.where(crossover_mask, trial_fitness, fitness)

        # Selection
        selection_mask = trial_fitness < fitness
        pop[selection_mask] = trial_pop[selection_mask]
        fitness[selection_mask] = trial_fitness[selection_mask]

        # Update the best solution and its objective function value
        new_best_idx = np.argmin(fitness)
        new_best_val = fitness[new_best_idx]
        if new_best_val < best_val:
            best_idx = new_best_idx
            best_sol = pop[best_idx]
            best_val = new_best_val

        if np.abs(best_val - true_mn) < 1e-5:
            return best_sol, best_val, i + 1
        # Check for convergence
        if np.std(pop) < tol:
            break
    return best_sol, best_val, np.NaN
