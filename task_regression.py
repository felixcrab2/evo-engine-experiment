# task_regression.py
"""
1D regression task:

  y = sin(x) + 0.3 x + 0.1 x^2 + ε

where:
  x ~ Uniform(x_min, x_max)
  ε ~ N(0, noise_std^2)

The model sees batches of (x, y) pairs drawn fresh every time.
This prevents overfitting to a single batch.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class RegressionTask:
    x_min: float = -5.0
    x_max: float = 5.0
    noise_std: float = 0.03

    def sample_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        x = np.random.uniform(self.x_min, self.x_max, size=(batch_size, 1)).astype(np.float32)
        y_clean = np.sin(x) + 0.3 * x + 0.1 * (x ** 2)
        noise = np.random.normal(0.0, self.noise_std, size=y_clean.shape).astype(np.float32)
        y = y_clean + noise
        return x, y

    @staticmethod
    def loss_fn(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Mean squared error:

          L = (1/N) Σ ||ŷ_i - y_i||^2
        """
        diff = y_pred - y_true
        return float(np.mean(diff * diff))
