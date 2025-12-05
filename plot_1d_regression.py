# analysis/plot_1d_regression.py

import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

from eval_curve import evaluate_model_curve
from pretty_print_model import model_to_string
from ops import build_op_registry
from task_regression import RegressionTask   # <-- make sure this matches your actual task file


def plot_evolved_model(best_model, op_registry, task):
    """
    Works ONLY for 1-D regression tasks.
    """
    print("Generating plot...")

    # Sample a grid from the task bounds
    xs = np.linspace(task.x_min, task.x_max, 500)

    # True curve
    ys_true = np.sin(xs) + 0.3*xs + 0.1*(xs**2)

    # Model curve
    ys_model = evaluate_model_curve(best_model, op_registry, xs)

    if ys_model is None:
        print("Model failed to evaluate on grid.")
        return

    plt.figure(figsize=(10,6))
    plt.plot(xs, ys_true, label="True Function", linewidth=3, color='black')
    plt.plot(xs, ys_model, label="Best Model", linewidth=2, color='red')

    plt.title("True Function vs Evolved Model")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path = "/Users/felixcrabtree/Desktop/Felix/PhD/Evo_Engine_Advanced/figure.png"
    plt.savefig(out_path)
    plt.close()

    print(f"Saved figure to: {out_path}")


if __name__ == "__main__":
    print("Loading best model...")

    # Load the best model saved by main.py
    with open("/Users/felixcrabtree/Desktop/Felix/PhD/Evo_Engine_Advanced/best_model.pkl", "rb") as f:
        best_model = pickle.load(f)

    op_registry = build_op_registry()
    task = RegressionTask()

    # Print model equation
    print("\nModel equation:")
    print(model_to_string(best_model, op_registry))

    # Generate and save plot
    plot_evolved_model(best_model, op_registry, task)
