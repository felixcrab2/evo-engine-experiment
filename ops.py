# ops.py
"""
Primitive operation definitions for the evolutionary model system.

Each operation o has:
- name
- min_args, max_args
- has_params (True/False)
- param_init_fn: creates θ parameters using input shapes
- forward_fn: maps inputs + params → output tensor (NumPy)

This version is TENSOR-AWARE:
- Assumes inputs are generally shape (B, S, D) or broadcastable to that.
- All ops are written to be generic w.r.t. batch/sequence dims.
"""

from dataclasses import dataclass
from typing import Callable, List, Dict, Any, Tuple, Optional
import numpy as np
import math


# =============================
# Operation Specification
# =============================

@dataclass
class OperationSpec:
    name: str
    min_args: int
    max_args: int
    has_params: bool
    param_init_fn: Optional[Callable[[List[Tuple[int, ...]]], Any]]
    forward_fn: Callable[[List[np.ndarray], Any], np.ndarray]


# =============================
# Unary / binary helpers
# =============================

def _forward_unary(xs, theta, fn):
    assert len(xs) == 1
    return fn(xs[0])


def _forward_binary(xs, theta, fn):
    assert len(xs) == 2
    return fn(xs[0], xs[1])


# =============================
# Elementwise mathematical primitives
# =============================

def relu_fn(x):
    return np.maximum(0, x)


def tanh_fn(x):
    return np.tanh(x)


def sigmoid_fn(x):
    return 1.0 / (1.0 + np.exp(-x))


def sin_fn(x):
    return np.sin(x)


def log_safe_fn(x):
    return np.log(np.abs(x) + 1e-8)


def exp_safe_fn(x):
    # Clip to avoid overflow
    return np.exp(np.clip(x, -20.0, 20.0))


def add_fn(a, b):
    return a + b


def sub_fn(a, b):
    return a - b


def mul_fn(a, b):
    return a * b


def div_safe_fn(a, b):
    return a / (b + 1e-8 * np.sign(b))


# =============================
# Linear layer primitive
# =============================

def linear_param_init(input_shapes: List[Tuple[int, ...]]):
    """
    Initialize θ = {W, b} for a linear layer applied to the last dimension.

    We assume x has shape (B, S, D_in) or (B, D_in), and we map D_in -> D_out.
    For now we keep D_out = D_in so shapes remain consistent everywhere.
    """
    if not input_shapes:
        # Fallback if called with dummy shapes
        d_in = 16
    else:
        in_shape = input_shapes[0]
        d_in = in_shape[-1] if len(in_shape) >= 1 else 16

    d_out = d_in  # keep same dimensionality to avoid shape explosions

    limit = math.sqrt(6.0 / (d_in + d_out))
    W = np.random.uniform(-limit, limit, size=(d_out, d_in)).astype(np.float32)
    b = np.zeros((d_out,), dtype=np.float32)
    return {"W": W, "b": b}


def linear_forward(xs: List[np.ndarray], theta):
    x = xs[0]
    W = theta["W"]  # (D_out, D_in)
    b = theta["b"]  # (D_out,)

    # Flatten last dimension for matmul
    orig_shape = x.shape
    d_in = W.shape[1]
    x_flat = x.reshape(-1, d_in)  # (B*S, D_in) or (B, D_in)
    y_flat = x_flat @ W.T + b  # (B*S, D_out)
    y = y_flat.reshape(*orig_shape[:-1], W.shape[0])
    return y


# =============================
# Scalar parameter op: scale
# =============================

def scale_param_init(input_shapes: List[Tuple[int, ...]]):
    # Learnable scalar coefficient w
    w = np.random.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
    return {"w": w}


def scale_forward(xs: List[np.ndarray], theta):
    # xs[0] is any shape; w is scalar with broadcasting
    w = theta["w"]
    return xs[0] * w


# =============================
# Affine parameter op: w*x + b
# =============================

def affine_param_init(input_shapes: List[Tuple[int, ...]]):
    w = np.random.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
    b = np.random.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
    return {"w": w, "b": b}


def affine_forward(xs: List[np.ndarray], theta):
    w = theta["w"]
    b = theta["b"]
    return xs[0] * w + b


# =============================
# Mix (soft branching) op
# =============================

def mix_forward(xs: List[np.ndarray], theta):
    """
    mix(A, B, g) = g * A + (1 - g) * B
    A, B, g are broadcastable tensors.
    """
    assert len(xs) == 3
    A, B, g = xs
    return g * A + (1.0 - g) * B


# =============================
# Reductions over last dimension
# =============================

def mean_last_forward(xs: List[np.ndarray], theta):
    x = xs[0]
    # Shape: (..., D) -> (..., 1)
    return np.mean(x, axis=-1, keepdims=True)


def sum_last_forward(xs: List[np.ndarray], theta):
    x = xs[0]
    return np.sum(x, axis=-1, keepdims=True)


# =============================
# LayerNorm over last dimension
# =============================

def layernorm_param_init(input_shapes: List[Tuple[int, ...]]):
    """
    Standard LayerNorm over last dimension:
    y = (x - μ) / sqrt(σ^2 + eps) * γ + β

    γ, β have shape (D,)
    """
    if not input_shapes:
        d = 16
    else:
        in_shape = input_shapes[0]
        d = in_shape[-1] if len(in_shape) >= 1 else 16

    gamma = np.ones((d,), dtype=np.float32)
    beta = np.zeros((d,), dtype=np.float32)
    return {"gamma": gamma, "beta": beta}


def layernorm_forward(xs: List[np.ndarray], theta):
    x = xs[0]
    gamma = theta["gamma"]  # (D,)
    beta = theta["beta"]    # (D,)

    # Compute mean and variance over last dimension
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    eps = 1e-5
    x_norm = (x - mean) / np.sqrt(var + eps)

    # Broadcast gamma, beta over batch and sequence dims
    # x has shape (..., D)
    # gamma, beta are (D,)
    return x_norm * gamma + beta


# =============================
# Softmax over last dimension
# =============================

def softmax_last_forward(xs: List[np.ndarray], theta):
    x = xs[0]
    # subtract max for numerical stability
    x_max = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - x_max)
    s = np.sum(e, axis=-1, keepdims=True)
    return e / (s + 1e-8)


# =============================
# Build operation registry
# =============================

def build_op_registry() -> Dict[str, OperationSpec]:
    ops: Dict[str, OperationSpec] = {}

    # Unary elementwise
    ops["relu"] = OperationSpec(
        "relu", 1, 1, False, None,
        lambda xs, th: _forward_unary(xs, th, relu_fn)
    )
    ops["tanh"] = OperationSpec(
        "tanh", 1, 1, False, None,
        lambda xs, th: _forward_unary(xs, th, tanh_fn)
    )
    ops["sigmoid"] = OperationSpec(
        "sigmoid", 1, 1, False, None,
        lambda xs, th: _forward_unary(xs, th, sigmoid_fn)
    )
    ops["sin"] = OperationSpec(
        "sin", 1, 1, False, None,
        lambda xs, th: _forward_unary(xs, th, sin_fn)
    )
    ops["log_safe"] = OperationSpec(
        "log_safe", 1, 1, False, None,
        lambda xs, th: _forward_unary(xs, th, log_safe_fn)
    )
    ops["exp_safe"] = OperationSpec(
        "exp_safe", 1, 1, False, None,
        lambda xs, th: _forward_unary(xs, th, exp_safe_fn)
    )

    # Binary
    ops["add"] = OperationSpec(
        "add", 2, 2, False, None,
        lambda xs, th: _forward_binary(xs, th, add_fn)
    )
    ops["sub"] = OperationSpec(
        "sub", 2, 2, False, None,
        lambda xs, th: _forward_binary(xs, th, sub_fn)
    )
    ops["mul"] = OperationSpec(
        "mul", 2, 2, False, None,
        lambda xs, th: _forward_binary(xs, th, mul_fn)
    )
    ops["div_safe"] = OperationSpec(
        "div_safe", 2, 2, False, None,
        lambda xs, th: _forward_binary(xs, th, div_safe_fn)
    )

    # Linear
    ops["linear"] = OperationSpec(
        "linear", 1, 1, True,
        linear_param_init, linear_forward
    )

    # Scalar multiplier
    #ops["scale"] = OperationSpec(
       # "scale", 1, 1, True,
       # scale_param_init, scale_forward
    #)

    # Affine transform (w*x + b)
    #ops["affine"] = OperationSpec(
       # "affine", 1, 1, True,
       # affine_param_init, affine_forward
    #)

    # Mix
    ops["mix"] = OperationSpec(
        "mix", 3, 3, False,
        None, mix_forward
    )

    # Reductions
    ops["mean_last"] = OperationSpec(
        "mean_last", 1, 1, False,
        None, mean_last_forward
    )
    ops["sum_last"] = OperationSpec(
        "sum_last", 1, 1, False,
        None, sum_last_forward
    )

    # LayerNorm
    ops["layernorm"] = OperationSpec(
        "layernorm", 1, 1, True,
        layernorm_param_init, layernorm_forward
    )

    # Softmax over last dim
    ops["softmax_last"] = OperationSpec(
        "softmax_last", 1, 1, False,
        None, softmax_last_forward
    )

    # NOTE: we can later add matmul/attention-type ops here,
    # but this already gives you a rich, transformer-like operator set
    # (linear, layernorm, softmax, mix, affine, etc.).
    return ops
