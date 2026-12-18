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
    return dict(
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
