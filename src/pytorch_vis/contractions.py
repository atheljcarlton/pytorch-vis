"""Named-index contraction plans independent of a backend's contraction schedule."""

from __future__ import annotations

import math
import string
from typing import Any, Iterator, Sequence


def einsum_plan(equation: str, shapes: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Expand right-aligned ellipses, repeated labels and implicit output labels."""
    spec = "".join(equation.split())
    left, arrow, rhs = spec.partition("->")
    terms = left.split(",")
    if len(terms) != len(shapes):
        raise ValueError("Operand count mismatch")

    def explicit(term: str) -> str:
        text = term.replace("...", "", 1)
        if any(c not in string.ascii_letters for c in text):
            raise ValueError("Invalid subscript")
        return text

    ranks = [len(shape) - len(explicit(term)) for term, shape in zip(terms, shapes)]
    ellipsis = [f"@{i}" for i in range(max(ranks, default=0))]

    def labels(term: str, rank: int) -> list[str]:
        if rank < 0 or (rank and "..." not in term):
            raise ValueError("Subscript rank mismatch")
        before, _, after = term.partition("...")
        return list(before) + (ellipsis[-rank:] if rank else []) + list(after)

    operands = [labels(term, r) for term, r in zip(terms, ranks)]
    sizes: dict[str, int] = {}
    repeated = []
    for axes, shape in zip(operands, shapes):
        local: dict[str, int] = {}
        for a, d in zip(axes, shape):
            if a in local:
                if local[a] != d:
                    raise ValueError("Diagonal dimensions must match")
                repeated.append(a)
            local[a] = d
            prior = sizes.get(a, 1)
            if d < 0 or (prior != d and 1 not in (prior, d)):
                raise ValueError("Incompatible sizes")
            sizes[a] = d if prior == 1 else prior
    if arrow:
        explicit(rhs)
        free = labels(rhs, len(ellipsis) if "..." in rhs else 0)
    else:
        free = ellipsis + sorted(a for a in sizes if left.count(a) == 1)
    if len(set(free)) != len(free) or not set(free) <= sizes.keys():
        raise ValueError("Invalid output labels")
    contracted = [a for a in sizes if a not in free]
    out_shape = [sizes[a] for a in free]
    volume = math.prod(out_shape)
    terms_per_output = math.prod(sizes[a] for a in contracted)
    plan = dict(
        equation=spec,
        operands=operands,
        shapes=[list(s) for s in shapes],
        free=free,
        contracted=contracted,
        sizes=sizes,
        repeated=repeated,
        batch=[a for a in free if sum(a in axes for axes in operands) > 1],
        broadcast=[
            [a for a, d in zip(axes, shape) if d == 1 and sizes[a] != 1]
            for axes, shape in zip(operands, shapes)
        ],
        shape=out_shape,
        products=terms_per_output,
        multiplications=volume * terms_per_output * (len(terms) - 1),
        additions=volume * max(0, terms_per_output - 1),
    )
    plan["math_equation"] = component_equation(plan)
    plan["paths"] = contraction_paths(plan)
    return plan


def component_equation(plan: dict[str, Any]) -> str:
    """Format explicit scalar component equation, e.g. Y[b,i,l] = Σ_j Σ_k A[b,i,j] B[b,j,k] C[k,l]."""
    names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lhs = f"Y[{','.join(plan['free'])}]" if plan["free"] else "Y"
    sums = " ".join(f"Σ_{ax}" for ax in plan["contracted"])
    rhs_terms = " ".join(
        f"{names[idx % len(names)]}[{','.join(axes)}]"
        for idx, axes in enumerate(plan["operands"])
    )
    return f"{lhs} = {sums + ' ' if sums else ''}{rhs_terms}"


def contraction_paths(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Enumerate candidate pairwise contraction orders with FLOP and intermediate memory estimates."""
    operands = plan["operands"]
    sizes = plan["sizes"]
    free = set(plan["free"])
    n = len(operands)
    if n < 2:
        return []
    names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def _eval_pair(
        axes_a: list[str], axes_b: list[str], rest_axes: list[list[str]], expr_a: str, expr_b: str
    ) -> dict[str, Any]:
        needed_after = free | {ax for ax in set().union(*rest_axes)} if rest_axes else free
        all_ab = []
        for ax in axes_a + axes_b:
            if ax not in all_ab:
                all_ab.append(ax)
        kept = [ax for ax in all_ab if ax in needed_after]
        contracted = [ax for ax in all_ab if ax not in needed_after]
        # Respect explicit output axis ordering at the final root step
        if not rest_axes:
            kept = list(plan["free"])
        out_shape = [sizes[ax] for ax in kept]
        out_elems = math.prod(out_shape) if out_shape else 1
        red_elems = math.prod(sizes[ax] for ax in contracted) if contracted else 1
        mults = out_elems * red_elems
        adds = out_elems * max(0, red_elems - 1)
        return {
            "expr": f"({expr_a} · {expr_b})",
            "step": f"{expr_a}[{','.join(axes_a)}] × {expr_b}[{','.join(axes_b)}] → [{','.join(kept)}]",
            "axes": kept,
            "contracted": contracted,
            "out_shape": out_shape,
            "out_elements": out_elems,
            "mults": mults,
            "adds": adds,
            "flops": mults + adds,
        }

    def _trace_order(order: list[tuple[int, int]], label: str) -> dict[str, Any]:
        nodes = [
            {"axes": list(dict.fromkeys(ax)), "expr": names[i % len(names)]}
            for i, ax in enumerate(operands)
        ]
        steps: list[dict[str, Any]] = []
        total_flops = 0
        peak_elems = 0
        for i, j in order:
            a = nodes[i]
            b = nodes[j]
            rest = [nodes[k]["axes"] for k in range(len(nodes)) if k not in (i, j)]
            res = _eval_pair(a["axes"], b["axes"], rest, a["expr"], b["expr"])
            steps.append(res)
            total_flops += res["flops"]
            if rest:
                peak_elems = max(peak_elems, res["out_elements"])
            lo, hi = min(i, j), max(i, j)
            nodes.pop(hi)
            nodes[lo] = {"axes": res["axes"], "expr": res["expr"]}
        return {
            "name": label,
            "expression": nodes[0]["expr"],
            "total_flops": total_flops,
            "peak_intermediate_elements": peak_elems,
            "final_elements": math.prod(plan["shape"]) if plan["shape"] else 1,
            "steps": steps,
        }

    candidates: list[dict[str, Any]] = []
    if n == 2:
        candidates.append(_trace_order([(0, 1)], "Pairwise"))
    else:
        # Left-to-right (e.g. (A @ B) @ C) and Right-to-left (e.g. A @ (B @ C))
        candidates.append(_trace_order([(0, 1)] * (n - 1), "Left-to-right"))
        rtl = [(n - 2 - k, n - 1 - k) for k in range(n - 1)]
        candidates.append(_trace_order(rtl, "Right-to-left"))
        # Greedy minimal-FLOP heuristic
        sim_axes = [list(dict.fromkeys(ax)) for ax in operands]
        greedy_order: list[tuple[int, int]] = []
        for _ in range(n - 1):
            best_pair, best_cost = (0, 1), float("inf")
            for i in range(len(sim_axes)):
                for j in range(i + 1, len(sim_axes)):
                    rest = [sim_axes[k] for k in range(len(sim_axes)) if k not in (i, j)]
                    cost = _eval_pair(sim_axes[i], sim_axes[j], rest, "X", "Y")["flops"]
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (i, j)
            i, j = best_pair
            greedy_order.append((i, j))
            rest = [sim_axes[k] for k in range(len(sim_axes)) if k not in (i, j)]
            merged = _eval_pair(sim_axes[i], sim_axes[j], rest, "X", "Y")["axes"]
            sim_axes.pop(j)
            sim_axes[i] = merged
        greedy_res = _trace_order(greedy_order, "Greedy min-FLOP")
        if all(c["expression"] != greedy_res["expression"] for c in candidates):
            candidates.append(greedy_res)
        # Direct unfactored summation baseline
        candidates.append(
            {
                "name": "Direct summation",
                "expression": f"Σ[{','.join(plan['contracted'])}]",
                "total_flops": plan["multiplications"] + plan["additions"],
                "peak_intermediate_elements": 0,
                "final_elements": math.prod(plan["shape"]) if plan["shape"] else 1,
                "steps": [
                    {
                        "expr": plan["math_equation"],
                        "step": f"{plan['products']} terms × {len(operands) - 1} mults per output",
                        "out_shape": plan["shape"],
                        "out_elements": math.prod(plan["shape"]) if plan["shape"] else 1,
                        "flops": plan["multiplications"] + plan["additions"],
                    }
                ],
            }
        )
    return candidates


def contraction_terms(
    plan: dict[str, Any], coord: Sequence[int]
) -> Iterator[list[tuple[int, ...]]]:
    """Yield one tuple of logical coordinates per operand for each product."""
    if any(not 0 <= i < d for i, d in zip(coord, plan["shape"], strict=True)):
        raise IndexError(coord)
    index = dict(zip(plan["free"], coord))
    axes = plan["contracted"]
    # Mixed radix counter avoids itertools.product's materialization of long ranges.
    for flat in range(plan["products"]):
        for a in reversed(axes):
            flat, index[a] = divmod(flat, plan["sizes"][a])
        yield [
            tuple(0 if d == 1 else index[a] for a, d in zip(names, shape))
            for names, shape in zip(plan["operands"], plan["shapes"])
        ]
