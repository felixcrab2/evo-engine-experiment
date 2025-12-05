# evolution.py
"""
Evolutionary loop:

- Binary tournaments between individuals
- Winner survives + reproduces (spawns mutated children)
- Loser dies
- Energy constraint: individuals exceeding time budget are 'dead'

Selection is based only on:
  - lower loss (primary)
  - lower energy (tie-breaker)
"""

from typing import List, Dict, Tuple
import random

from ops import OperationSpec
from task_regression import RegressionTask
from individual import Individual, evaluate_individual
from mutate import mutate_model, random_initial_model


def tournament(a: Individual, b: Individual, eps_loss: float = 1e-6) -> Tuple[Individual, Individual]:
    """Binary tournament."""
    if not a.alive and not b.alive:
        return a, b

    if a.alive and not b.alive:
        return a, b
    if b.alive and not a.alive:
        return b, a

    # both alive
    if abs(a.loss - b.loss) > eps_loss:
        return (a, b) if a.loss < b.loss else (b, a)
    else:
        return (a, b) if a.energy_ms <= b.energy_ms else (b, a)


def evolve_population(
    num_generations: int,
    population_size: int,
    offspring_per_win: int,
    task: RegressionTask,
    op_registry: Dict[str, OperationSpec],
    energy_limit_ms: float,
    batch_size: int,
    config: Dict,                     # <--- NOTE: config is now passed in
) -> List[Individual]:
    """
    Main evolutionary driver.
    """

    # ---------------------------------------
    # INITIAL POPULATION
    # ---------------------------------------
    population: List[Individual] = []
    for _ in range(population_size):
        model = random_initial_model(op_registry)
        ind = Individual(model=model)
        evaluate_individual(
            ind, task, op_registry, energy_limit_ms, batch_size,
            config["use_soft_energy"], config["energy_penalty_lambda"]
        )
        population.append(ind)

    # ---------------------------------------
    # GENERATION LOOP
    # ---------------------------------------
    for gen in range(num_generations):
        print(f"\n=== Generation {gen} ===")

        # Re-evaluate individuals on a fresh batch
        for ind in population:
            evaluate_individual(
                ind, task, op_registry, energy_limit_ms, batch_size,
                config["use_soft_energy"], config["energy_penalty_lambda"]
            )

        random.shuffle(population)
        new_population: List[Individual] = []

        # ---------------------------------------
        # TOURNAMENTS
        # ---------------------------------------
        i = 0
        new_population: List[Individual] = []

        while i < len(population):

            if i + 1 >= len(population):
                new_population.append(population[i])
                break

            a = population[i]
            b = population[i + 1]
            i += 2

            winner, loser = tournament(a, b)

            # Winner always survives
            new_population.append(winner)

            # ---------------------------------------
            # PRODUCE EXACTLY `offspring_per_win` FEASIBLE CHILDREN
            # ---------------------------------------

            MAX_ATTEMPTS = 500

            for _ in range(offspring_per_win):

                feasible_child = None

                # Try repeatedly until a fast child appears
                for attempt in range(MAX_ATTEMPTS):

                    child_model = mutate_model(winner.model, op_registry)
                    child_ind = Individual(model=child_model)

                    # SCREENING evaluation → only energy check
                    evaluate_individual(
                        child_ind, task, op_registry,
                        energy_limit_ms,
                        batch_size,
                        use_soft_energy=False,
                        energy_penalty_lambda=0.0,
                        screening=True
                    )

                    # Accept only feasible children
                    if child_ind.alive:
                        # Full evaluation for ranking
                        evaluate_individual(
                            child_ind, task, op_registry,
                            energy_limit_ms,
                            batch_size,
                            config["use_soft_energy"],
                            config["energy_penalty_lambda"],
                            screening=False,
                        )
                        feasible_child = child_ind
                        break

                if feasible_child is not None:
                    new_population.append(feasible_child)
                else:
                    # Grace fallback: duplicate parent
                    new_population.append(winner)


        # ---------------------------------------
        # POPULATION SIZE CORRECTION
        # ---------------------------------------
        if len(new_population) > population_size:
            new_population.sort(key=lambda ind: (ind.loss, ind.energy_ms))
            population = new_population[:population_size]

        elif len(new_population) < population_size:
            while len(new_population) < population_size:
                model = random_initial_model(op_registry)
                ind = Individual(model=model)
                evaluate_individual(
                    ind, task, op_registry, energy_limit_ms, batch_size,
                    config["use_soft_energy"], config["energy_penalty_lambda"]
                )
                if ind.alive:
                    new_population.append(ind)
            population = new_population

        else:
            population = new_population

        # ---------------------------------------
        # LOG BEST INDIVIDUAL
        # ---------------------------------------
        best = min(population, key=lambda ind: ind.loss)
        print(f"Best loss: {best.loss:.6f}, energy: {best.energy_ms:.4f} ms")

    return population
