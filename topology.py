"""Deterministic annealing of a resilient terminal graph. No external compiler needed."""
import math

import numpy as np
from numba import njit


@njit
def toggle(i, active, edge, length, w, counts, catch, pop, hits):
    sign = -1 if active[i] else 1
    active[i] = not active[i]
    u, v = edge[i, 0], edge[i, 1]
    w[u, v] = w[v, u] = length[i] if sign == 1 else 1e6
    delta = 0.
    for j in range(counts[i], counts[i+1]):
        k = catch[j]
        hits[k] += sign
        if hits[k] == (1 if sign == 1 else 0):
            delta += sign * pop[k]
    return sign * length[i], delta


@njit
def metrics(inv, edge, chosen, size, w, d, adj, deg, order, low, parent, stack, it):
    n = len(inv)
    deg[:] = 0
    order[:] = 0
    for i in range(size):
        k = chosen[i]
        u, v = edge[k, 0], edge[k, 1]
        adj[u, deg[u]] = v
        adj[v, deg[v]] = u
        deg[u] += 1
        deg[v] += 1
    for u in range(n):
        if not deg[u]:
            return 1e6, 0.

    # Iterative lowlink traversal also rejects disconnected proposals.
    stack[0] = 0
    order[0] = low[0] = stamp = 1
    parent[0] = -1
    it[0] = depth = 0
    bridges = 0.
    while depth >= 0:
        u = stack[depth]
        if it[u] == deg[u]:
            depth -= 1
            p = parent[u]
            if p >= 0:
                if low[u] > order[p]:
                    bridges += w[u, p]
                low[p] = min(low[p], low[u])
            continue
        v = adj[u, it[u]]
        it[u] += 1
        if v == parent[u]:
            continue
        if order[v] == 0:
            stamp += 1
            depth += 1
            order[v] = low[v] = stamp
            parent[v] = u
            stack[depth] = v
            it[v] = 0
        else:
            low[u] = min(low[u], order[v])
    if stamp != n:
        return 1e6, 0.

    # Eliminate peripheral terminals by adding shortcuts among their remaining
    # neighbours, then expand in reverse order to get the entire distance matrix.
    d[:, :] = w
    for k in range(n-1, 0, -1):
        m = 0
        for i in range(k):
            if d[k, i] < 1e6:
                adj[k, m] = i
                m += 1
        deg[k] = m
        for a in range(m):
            i = adj[k, a]
            for b in range(a):
                j = adj[k, b]
                z = d[k, i] + d[k, j]
                if z < d[i, j]:
                    d[i, j] = d[j, i] = z
    det = 0.
    for k in range(1, n):
        for a in range(deg[k]):
            j = adj[k, a]
            link = d[k, j]
            for i in range(k):
                d[k, i] = min(d[k, i], link + d[j, i])
        for i in range(k):
            d[i, k] = d[k, i]
            det += d[k, i] * inv[k, i]
    return det, bridges


@njit
def rand(state):
    return (1664525 * state + 1013904223) & 0xffffffff


@njit
def anneal(inv, edge, length, pop, counts, catch, start, steps, state, direct, cut, price, target,
           initial_temp=1.9):
    n, m = len(inv), len(edge)
    w = np.full((n, n), 1e6)
    for i in range(n):
        w[i, i] = 0.
    d = np.empty_like(w)
    adj = np.empty((n, n), dtype=np.int64)
    deg, order, low, parent, stack, it = np.empty((6, n), dtype=np.int64)
    active = np.zeros(m, dtype=np.bool_)
    hits = np.zeros(len(pop), dtype=np.int64)
    chosen = np.empty(m, dtype=np.int64)
    size = len(start)
    chosen[:size] = start
    total = served = 0.
    for k in start:
        l, c = toggle(k, active, edge, length, w, counts, catch, pop, hits)
        total += l
        served += c
    det, bridges = metrics(inv, edge, chosen, size, w, d, adj, deg, order, low, parent, stack, it)
    f = total + 500*max(0., det-direct) + 1.55*max(0., bridges-cut*total) + price*max(0., target-served)
    best = start.copy()
    opt = f
    for t in range(steps):
        state = rand(state)
        action = (state >> 8) % 10
        add, pos = -1, -1
        if action != 0:
            state = rand(state)
            add = (state >> 8) % m
        if action != 1:
            state = rand(state)
            pos = (state >> 8) % size
        if (add >= 0 and active[add]) or (add < 0 and size == n-1):
            continue
        if action >= 5:
            a, b = edge[add, 0], edge[add, 1]
            for _ in range(size):
                k = chosen[pos]
                u, v = edge[k, 0], edge[k, 1]
                if a == u or a == v or b == u or b == v:
                    break
                pos = (pos + 1) % size
        old = -1
        tl, tc = total, served
        if pos >= 0:
            old = chosen[pos]
            l, c = toggle(old, active, edge, length, w, counts, catch, pop, hits)
            tl += l
            tc += c
            size -= 1
            chosen[pos] = chosen[size]
        if add >= 0:
            l, c = toggle(add, active, edge, length, w, counts, catch, pop, hits)
            tl += l
            tc += c
            chosen[size] = add
            size += 1
        det, bridges = metrics(inv, edge, chosen, size, w, d, adj, deg, order, low, parent, stack, it)
        val = tl + 500*max(0., det-direct) + 1.55*max(0., bridges-cut*tl) + price*max(0., target-tc)
        accept = val < f
        if not accept:
            state = rand(state)
            temp = initial_temp * math.exp(-5.4 * t / steps)
            accept = (state + .5) / 4294967296. < math.exp((f-val) / temp)
        if accept:
            f, total, served = val, tl, tc
            if f < opt:
                opt = f
                best = chosen[:size].copy()
        else:
            if add >= 0:
                size -= 1
                toggle(add, active, edge, length, w, counts, catch, pop, hits)
            if pos >= 0:
                chosen[size] = chosen[pos]
                chosen[pos] = old
                size += 1
                toggle(old, active, edge, length, w, counts, catch, pop, hits)
    return best
