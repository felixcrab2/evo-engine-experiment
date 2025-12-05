# node.py
"""
Node definition for the evolutionary model system.

Each Node corresponds to:
    v_i = F_{op_name}( (v_j)_{j in args}, theta )

- op_name: string key into the operation registry (see ops.py)
- args: list of integer indices of inputs (0 = input x, 1..M = previous nodes)
- theta: parameters (if any) for this node; can be None or a dict of np.ndarrays
"""

from dataclasses import dataclass
from typing import List, Any


@dataclass
class Node:
    op_name: str
    args: List[int]
    theta: Any = None
