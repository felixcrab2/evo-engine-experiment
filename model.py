# model.py
"""
Model definition for strict sequential chain+skip-to-input pipeline.

Every node depends on the previous node and the input x.
All nodes are always used; no dead nodes.
"""

from typing import Dict, List
import numpy as np

from node import Node
from ops import OperationSpec

class Model:
    def __init__(self, nodes: List[Node], output_idx: int):
        self.nodes = nodes
        self.output_idx = output_idx

    def forward(
        self,
        x_batch: np.ndarray,
        op_registry: Dict[str, OperationSpec],
        energy_limit_ms: float = None,
    ):
        import time
        start = time.perf_counter()
        values: Dict[int, np.ndarray] = {0: x_batch}
        try:
            for i, node in enumerate(self.nodes, start=1):
                op_spec = op_registry[node.op_name]
                # Always take prev node and x as args, except node 1 which only gets x
                if i == 1:
                    inputs = [x_batch]
                else:
                    inputs = [values[i-1], x_batch]
                out = op_spec.forward_fn(inputs, node.theta)
                if out is None or not np.isfinite(out).all():
                    return None, False
                values[i] = out
                if energy_limit_ms is not None:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    if elapsed_ms > energy_limit_ms:
                        return None, False
            return values[self.output_idx], True
        except Exception:
            return None, False
