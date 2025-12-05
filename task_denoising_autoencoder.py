# task_denoising_autoencoder.py
"""
Denoising sequence autoencoder task.

Input:
    x_noisy = x + noise
Target:
    y = x

This forces the model to learn smoothing, nonlinear transformations,
and structure extraction rather than just copying input.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class DenoisingAutoencoderTask:
    seq_len: int = 8
    d_model: int = 16
    noise_std: float = 0.3   # adjustable — 0.2 to 0.5 works well

    def sample_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            x_noisy: (B, S, D)
            y:       (B, S, D) clean target
        """
        # clean signal
        x = np.random.normal(
            loc=0.0,
            scale=1.0,
            size=(batch_size, self.seq_len, self.d_model)
        ).astype(np.float32)

        # add noise
        noise = np.random.normal(
            0.0,
            self.noise_std,
            size=x.shape
        ).astype(np.float32)

        x_noisy = x + noise
        y = x

        return x_noisy, y

    @staticmethod
    def loss_fn(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Mean squared error over all elements.
        """
        diff = y_pred - y_true
        return float(np.mean(diff * diff))
