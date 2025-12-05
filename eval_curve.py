# eval_curve.py

import numpy as np

def evaluate_model_curve(model, op_registry, xs, energy_limit_ms=5.0):
    """
    Evaluate a 1-D model on a grid of x-values.
    xs: numpy array of shape (N,)
    Returns a numpy array of shape (N,) or None if model fails.
    """

    # Convert xs → (N, 1)
    x_batch = xs.reshape(-1, 1).astype(np.float32)

    # Forward pass through the model
    y_pred, alive = model.forward(
        x_batch=x_batch,
        op_registry=op_registry,
        energy_limit_ms=energy_limit_ms
    )

    if (not alive) or (y_pred is None):
        return None

    return y_pred.reshape(-1)
