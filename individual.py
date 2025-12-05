# individual.py
"""
Individual wrapper around a Model.

Stores:
  - model
  - loss (float)
  - energy_ms (float time per forward pass)
  - alive (bool)
"""

from dataclasses import dataclass
from typing import Dict
import time
import numpy as np

from model import Model
from ops import OperationSpec
from task_regression import RegressionTask
from mutate import count_active_nodes

# Set your global minimum here (change as desired)
MIN_ACTIVE_NODES = 25

@dataclass
class Individual:
    model: Model
    loss: float = float("inf")
    energy_ms: float = float("inf")
    alive: bool = True

def evaluate_individual(
    individual: Individual,
    task: RegressionTask,
    op_registry: Dict[str, OperationSpec],
    energy_limit_ms: float,
    batch_size: int,
    use_soft_energy: bool,
    energy_penalty_lambda: float,
    screening: bool = False,
):
    """
    screening=True:
        - Only checks energy feasibility
        - No soft penalties
        - No MSE computation
        - No full evaluation cost

    screening=False:
        - Full evaluation mode (for population update and loss ranking)
    """

    x_batch, y_batch = task.sample_batch(batch_size)

    start = time.perf_counter()
    y_pred, alive_forward = individual.model.forward(
        x_batch=x_batch,
        op_registry=op_registry,
        energy_limit_ms=energy_limit_ms,   # ALWAYS enforce hard cutoff
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    # -------------------------
    # SCREENING MODE
    # -------------------------
    if screening:
        individual.energy_ms = elapsed_ms
        individual.alive = alive_forward and (elapsed_ms <= energy_limit_ms)
        return

    # -------------------------
    # FULL EVALUATION MODE
    # -------------------------

    # If the model died in forward pass → invalid
    if not alive_forward or y_pred is None:
        individual.loss = float("inf")
        individual.energy_ms = elapsed_ms
        individual.alive = False
        return

    # Base MSE
    base_loss = task.loss_fn(y_pred, y_batch)

    if not use_soft_energy:
        # Hard energy mode → strict rejection
        if elapsed_ms > energy_limit_ms:
            individual.loss = float("inf")
            individual.energy_ms = elapsed_ms
            individual.alive = False
            return
        individual.loss = base_loss
        individual.energy_ms = elapsed_ms
        individual.alive = True
    else:
        # Soft energy mode
        penalty = energy_penalty_lambda * max(0, elapsed_ms - energy_limit_ms)
        individual.loss = base_loss + penalty
        individual.energy_ms = elapsed_ms
        individual.alive = True

    # ----------------------------------------------------
    # ENFORCE MINIMUM ACTIVE NODE COUNT (COMPLEXITY RULE)
    # ----------------------------------------------------
    active_nodes = count_active_nodes(individual.model)
    if active_nodes < MIN_ACTIVE_NODES:
        # Reject this model for being too simple
        individual.loss = float("inf")
        individual.alive = False
        # Optional: print for debug
        # print(f"REJECTED for low complexity: {active_nodes} < {MIN_ACTIVE_NODES}")
        return
