# mutate.py
"""
Mutation operators for strict sequential chain models with skip connection to input.
No dead nodes. Mutations only change operator type or parameters.
"""

from typing import Dict, List
import random
import numpy as np

from node import Node
from model import Model
from ops import OperationSpec

# =======================
# === MUTATION KNOBS ====
# =======================

MIN_ACTIVE_NODES = 2
INIT_NODES_MIN = 5
INIT_NODES_MAX = 40   # Reasonable chain depth for experiments

PARAM_MUTATION_SIGMA = 0.15

DEFAULT_SEQ_LEN = 8
DEFAULT_D_MODEL = 16

# =============================
# Utility: deep copy a Model
# =============================

def copy_model(model: Model) -> Model:
    new_nodes: List[Node] = []
    for node in model.nodes:
        if isinstance(node.theta, dict):
            new_theta = {k: v.copy() for k, v in node.theta.items()}
        else:
            new_theta = node.theta
        new_nodes.append(Node(op_name=node.op_name, args=list(node.args), theta=new_theta))
    return Model(nodes=new_nodes, output_idx=model.output_idx)

# =============================
# Parameter mutation
# =============================

def mutate_parameters(node: Node, op_spec: OperationSpec, sigma: float = PARAM_MUTATION_SIGMA) -> None:
    if not op_spec.has_params or node.theta is None:
        return
    if random.random() < 0.05:
        # Full reset
        dummy_shape = (1, DEFAULT_SEQ_LEN, DEFAULT_D_MODEL)
        node.theta = op_spec.param_init_fn([dummy_shape])
        return
    for k, arr in node.theta.items():
        noise = np.random.normal(0.0, sigma, size=arr.shape).astype(arr.dtype)
        node.theta[k] = arr + noise

# =============================
# Chain mutations only!
# =============================

def mutate_model(parent: Model, op_registry: Dict[str, OperationSpec]) -> Model:
    """
    Only allowed mutations:
      - change the op at any node (i.e., swap relu to sigmoid)
      - mutate the parameters at any node
      - with small prob: insert a new node in the chain (as a copy+mutate of its parent)
      - with small prob: remove a node (can't go below MIN_ACTIVE_NODES)
    """
    child = copy_model(parent)
    num_nodes = len(child.nodes)

    # --- operator mutation ---
    for i, node in enumerate(child.nodes):
        # with prob 0.2, swap op type to a random op
        if random.random() < 0.2:
            op_names = list(op_registry.keys())
            new_op = random.choice([op for op in op_names if op != node.op_name])
            node.op_name = new_op
            # Reset params if required
            op_spec = op_registry[new_op]
            if op_spec.has_params:
                dummy_shape = (1, DEFAULT_SEQ_LEN, DEFAULT_D_MODEL)
                node.theta = op_spec.param_init_fn([dummy_shape])
            else:
                node.theta = None
        # with prob 0.5, mutate params
        if random.random() < 0.5:
            op_spec = op_registry[node.op_name]
            mutate_parameters(node, op_spec)

    # --- structure mutation: insert or remove node ---
    # insert new node with prob 0.1 (max capped)
    if random.random() < 0.1 and num_nodes < INIT_NODES_MAX:
        # Insert after random position
        idx = random.randint(1, num_nodes)  # after node idx-1
        op_name = random.choice(list(op_registry.keys()))
        op_spec = op_registry[op_name]
        k = 2  # always (prev node, x)
        # Args: [prev node, x] for chain+skip, i.e., [idx, 0]
        args = [idx, 0]
        theta = None
        if op_spec.has_params:
            dummy_shape = (1, DEFAULT_SEQ_LEN, DEFAULT_D_MODEL)
            theta = op_spec.param_init_fn([dummy_shape])
        new_node = Node(op_name=op_name, args=args, theta=theta)
        child.nodes.insert(idx, new_node)
        child.output_idx = len(child.nodes)
        # Fix all subsequent nodes' prev-node arg
        for j in range(idx+1, len(child.nodes)):
            child.nodes[j].args = [j, 0]

    # remove a node with prob 0.1 (min capped)
    if random.random() < 0.1 and num_nodes > MIN_ACTIVE_NODES:
        idx = random.randint(1, num_nodes-1)  # can't remove input node (idx=0)
        child.nodes.pop(idx)
        child.output_idx = len(child.nodes)
        # Fix all subsequent nodes' prev-node arg
        for j in range(idx, len(child.nodes)):
            child.nodes[j].args = [j, 0]

    # output is always last node
    child.output_idx = len(child.nodes)
    return child

# =============================
# Random initial model: chain+skip
# =============================

def random_initial_model(op_registry: Dict[str, OperationSpec]) -> Model:
    num_nodes = random.randint(INIT_NODES_MIN, INIT_NODES_MAX)
    nodes: List[Node] = []
    for i in range(1, num_nodes + 1):
        op_name = random.choice(list(op_registry.keys()))
        spec = op_registry[op_name]
        k = 2 if i > 1 else 1
        if i == 1:
            args = [0]
        else:
            args = [i-1, 0]  # prev node, x
        theta = None
        if spec.has_params:
            dummy_shape = (1, DEFAULT_SEQ_LEN, DEFAULT_D_MODEL)
            theta = spec.param_init_fn([dummy_shape])
        nodes.append(Node(op_name=op_name, args=args, theta=theta))
    output_idx = num_nodes
    return Model(nodes=nodes, output_idx=output_idx)

# =============================
# Complexity checker (still useful)
# =============================

def count_active_nodes(model):
    return len(model.nodes)  # All nodes are always active in this regime!
