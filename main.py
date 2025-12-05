# main.py
"""
Entry point for running the evolutionary system.

To run:
    python main.py

This will:
- build the op registry
- create a task (sequence autoencoder by default)
- evolve a population for a number of generations
- print the best loss each generation
"""

import random
import numpy as np
import pickle

from ops import build_op_registry
from evolution import evolve_population
from pretty_print_model import model_to_string
from mutate import count_active_nodes


from task_regression import RegressionTask  # still available if you want 1D

from task_denoising_autoencoder import DenoisingAutoencoderTask




def main():
    random.seed(0)
    np.random.seed(0)

    op_registry = build_op_registry()

    # ---- Choose TASK here ----
    # Sequence autoencoder on (B, S, D)
    task = DenoisingAutoencoderTask(seq_len=8, d_model=16, noise_std=0.3)

    # If you want to switch back to 1-D regression:
    # task = RegressionTask()

    config = {
        "use_soft_energy": False,
        "energy_penalty_lambda": 10.0,
    }

    final_pop = evolve_population(
        num_generations=100,       # adjust as you like
        population_size=10,
        offspring_per_win=2,
        task=task,
        op_registry=op_registry,
        energy_limit_ms=10.0,       # ms per forward pass
        batch_size=32,
        config=config,
    )

    # After evolution, inspect best individual
    best = min(final_pop, key=lambda ind: ind.loss)

    print("\n=== Final best individual ===")
    print(f"Loss: {best.loss:.6f}, energy: {best.energy_ms:.4f} ms")
    print("\nFinal best model equation:\n")
    print("Active nodes in best model:", count_active_nodes(best.model))
    print(model_to_string(best.model, op_registry))

    with open("best_model.pkl", "wb") as f:
        pickle.dump(best.model, f)

    
    


if __name__ == "__main__":
    main()
