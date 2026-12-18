/** Visual indexing. All public indices are original logical, row-major indices. */
(function(global) {
  "use strict";
  const product = a => a.reduce((x, y) => x * y, 1);
  const positive = n => Number.isSafeInteger(n) && n > 0;

  function primes(n) {
    if (!positive(n)) throw RangeError("Expected a positive integer");
    const factors = [];
    for (let i = 2; i * i <= n; i += i === 2 ? 1 : 2) {
      while (n % i === 0) {
        factors.push(i);
        n /= i;
      }
    }
    if (n > 1) factors.push(n);
    return factors;
  }

  function* divisors(n) {
    if (!positive(n)) throw RangeError("Expected a positive integer");
    const high = [];
    for (let i = 1; i * i <= n; ++i)
      if (n % i === 0) {
        yield i;
        if (i * i !== n) high.push(n / i);
      }
    yield* high.reverse();
  }

  // Enumerate by rank. Prefix constraints prune whole subtrees before recursion.
  function* shapes(n, maxRank = 5, {
    ones = true,
    prefix = [],
    rank = null
  } = {}) {
    if (!positive(maxRank) || !Number.isSafeInteger(n) || n < 0) throw RangeError("Invalid bounds");
    if (!n || !prefix.every(positive) || n % product(prefix) || (!ones && prefix.includes(1))) return;
    const path = prefix.slice();

    function* visit(left, slots) {
      if (!slots) {
        if (left === 1) yield path.slice();
        return;
      }
      if (!ones && 2 ** slots > left) return;
      if (slots === 1) {
        yield [...path, left];
        return;
      }
      for (const d of divisors(left)) {
        if (!ones && d === 1) continue;
        path.push(d);
        yield* visit(left / d, slots - 1);
        path.pop();
      }
    }
    for (let k = Math.max(1, prefix.length); k <= maxRank; k++) {
      if (rank === null || rank === k) yield* visit(n / product(prefix), k - prefix.length);
    }
  }

  function check(shape, n, maxRank = 64) {
    if (shape.length > maxRank || !shape.every(positive) || product(shape) !== n || !positive(n))
      throw RangeError("Use positive dimensions with product " + n + " and rank ≤ " + maxRank);
    return shape;
  }

  function split(shape, axis, parts, maxRank = 64) {
    check(parts, shape[axis], maxRank);
    return check(shape.toSpliced(axis, 1, ...parts), product(shape), maxRank);
  }

  function merge(shape, axis, count) {
    if (axis < 0 || count < 1 || axis + count > shape.length) throw RangeError("Invalid axes");
    return shape.toSpliced(axis, count, product(shape.slice(axis, axis + count)));
  }

  function permutation(order, n) {
    if (order.length !== n || new Set(order).size !== n ||
      order.some(i => !Number.isInteger(i) || i < 0 || i >= n)) throw RangeError(
      "Expected a permutation of axes 0…" + (n - 1));
    return order;
  }

  function coords(i, shape) {
    if (!Number.isSafeInteger(i) || i < 0 || i >= product(shape)) throw RangeError("Index outside tensor");
    const c = [];
    for (let d = shape.length - 1; d >= 0; --d) {
      c[d] = i % shape[d];
      i = Math.floor(i / shape[d]);
    }
    return c;
  }

  function flat(c, shape) {
    if (c.length !== shape.length) throw RangeError("Coordinate rank mismatch");
    return c.reduce((i, x, d) => {
      if (!Number.isSafeInteger(x) || x < 0 || x >= shape[d]) throw RangeError("Coordinate outside tensor");
      return i * shape[d] + x;
    }, 0);
  }

  function offset(t, c) {
    if (!t.storage_id || t.stride.length !== c.length) return null;
    const x = c.reduce((a, b, i) => a + b * t.stride[i], t.storage_offset);
    return Number.isSafeInteger(x) ? x : null;
  }

  function logical(t, i) {
    if (!t.sampled) return i;
    return flat(coords(i, t.display_shape).map((v, d) => v * t.sample_steps[d]), t.shape);
  }

  function slot(t, i) {
    if (!t.sampled) return i;
    if(!t.values.length)return -1;
    const c = coords(i, t.shape);
    if (c.some((v, d) => v % t.sample_steps[d])) return -1;
    return flat(c.map((v, d) => v / t.sample_steps[d]), t.display_shape);
  }

  function value(t, i) {
    return t.page?.[i] ?? t.values[slot(t, i)] ?? null;
  }

  function visual(i, shape, order, perm) {
    const c = order === "column" ? coords(i, shape.slice().reverse()).reverse() : coords(i, shape);
    return perm ? perm.map(d => c[d]) : c;
  }
  global.Geometry = {
    product,
    primes,
    divisors,
    shapes,
    check,
    split,
    merge,
    permutation,
    coords,
    flat,
    offset,
    logical,
    slot,
    value,
    visual
  };
})(globalThis);