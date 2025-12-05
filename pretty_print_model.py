# pretty_print_model.py

def safe_get(args, i, default="?"):
    """Return args[i] if exists, otherwise a placeholder."""
    return args[i] if i < len(args) else default


def node_to_string(idx, model, op_registry, memo):
    """Recursively convert node idx into a symbolic string."""
    if idx == 0:
        return "x"

    if idx in memo:
        return memo[idx]

    node = model.nodes[idx - 1]  # nodes are 1-indexed logically
    op = node.op_name
    args = node.args

    arg_strs = [node_to_string(a, model, op_registry, memo) for a in args]

    a0 = safe_get(arg_strs, 0)
    a1 = safe_get(arg_strs, 1)
    a2 = safe_get(arg_strs, 2)

    # ---- Symbolic rendering ----
    if op == "add":
        s = f"({a0} + {a1})"
    elif op == "sub":
        s = f"({a0} - {a1})"
    elif op == "mul":
        s = f"({a0} * {a1})"
    elif op == "div_safe":
        s = f"({a0} / ({a1} + eps))"

    elif op == "relu":
        s = f"relu({a0})"
    elif op == "tanh":
        s = f"tanh({a0})"
    elif op == "sigmoid":
        s = f"sigmoid({a0})"
    elif op == "sin":
        s = f"sin({a0})"
    elif op == "log_safe":
        s = f"log(|{a0}| + eps)"
    elif op == "exp_safe":
        s = f"exp_clipped({a0})"

    elif op == "mean_last":
        s = f"mean_last({a0})"
    elif op == "sum_last":
        s = f"sum_last({a0})"

    elif op == "mix":
        if len(arg_strs) >= 3:
            s = f"mix({a0}, {a1}, {a2})"
        else:
            s = f"mix({', '.join(arg_strs)})"

    elif op == "scale":
        if node.theta is None or "w" not in node.theta:
            s = f"scale({a0}, w=?)"
        else:
            w = node.theta["w"]
            w_val = float(w[0]) if hasattr(w, "__len__") else float(w)
            s = f"({w_val:.4f} * {a0})"

    elif op == "affine":
        if node.theta is None or "w" not in node.theta or "b" not in node.theta:
            s = f"affine({a0}, w=?, b=?)"
        else:
            w = node.theta["w"]
            b = node.theta["b"]
            w_val = float(w[0]) if hasattr(w, "__len__") else float(w)
            b_val = float(b[0]) if hasattr(b, "__len__") else float(b)
            s = f"({w_val:.4f} * {a0} + {b_val:.4f})"

    elif op == "linear":
        if node.theta is None or "W" not in node.theta:
            s = f"linear({a0}, W=?, b=?)"
        else:
            # For readability, don't dump full matrices (they get huge).
            s = f"linear({a0})"

    elif op == "layernorm":
        s = f"layernorm({a0})"

    elif op == "softmax_last":
        s = f"softmax_last({a0})"

    else:
        # Fallback for unknown ops
        s = f"{op}({', '.join(arg_strs)})"

    memo[idx] = s
    return s


def model_to_string(model, op_registry):
    memo = {}
    return node_to_string(model.output_idx, model, op_registry, memo)
