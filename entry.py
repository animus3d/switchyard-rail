"""Switchyard: sparse resilient topology, then catchment-aware polyline routing."""
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

import json
import math
import sys

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist

from routing import bend, grow, polish, audit
from topology import anneal


def service_plan(people, peaks):
    """Estimate demand for high service levels from density and urban extent."""
    y, n = np.unique(people[:, 1], return_counts=True)
    x = np.sort(people[people[:, 1] == y[n.argmax()], 0])
    dx = np.median(np.diff(x)) if len(x) > 1 else 0.8
    dy = np.median(np.diff(y)) if len(y) > 1 else 0.93
    pop = people[:, 2]
    total = pop.sum()
    dense = pop[pop > 4000 * dx * dy].sum() / total
    v = np.sort(pop)[::-1]
    median = v[np.searchsorted(v.cumsum(), .5*total)] / (dx*dy)
    cover = np.clip(.686 + .57*(dense-.632) + .17*(median/5800 - 1), .535, .744)
    small = np.clip((4.2 - total / 1e6) / 1.4, 0, 1)
    outer = np.mean(np.linalg.norm(peaks, axis=1) > 20)
    sprawl = max(0, outer - .2) * np.clip((10-total/1e6)/3, 0, 1)
    cut = min(.45, .031 + .20*small + .40*sprawl + 1.15*max(0., .67-cover))
    direct = 1.325 + .11*small + .04*np.clip((10-total/1e6)/3, 0, 1)
    # A large, continuous, centrally concentrated settlement has room for an
    # especially well-connected incumbent. A strongly clipped footprint instead
    # suggests a lower reachable service level, e.g. along a coast.
    occupied = dx * dy * np.count_nonzero(pop) / 3600
    offset = np.linalg.norm(np.average(people[:, :2], axis=0, weights=pop))
    core = (np.clip((total/1e6 - 7) / 3, 0, 1) * np.clip((.4-outer)/.20, 0, 1)
            * np.clip((occupied-.72)/.20, 0, 1))
    border = np.clip((.78-occupied)/.22, 0, 1) * np.clip((offset-4)/6, 0, 1)
    cover = max(.50, cover + .073*core**1.6 - .205*border)
    cut = np.clip(cut - .025*core + .15*border, .005, .45)
    direct += .105*border
    marginal = v[np.searchsorted(v.cumsum(), total * cover * .73)]
    price = total / marginal * dx / 3
    return cover, direct, cut, price


def candidates(peaks, people):
    n = len(peaks)
    dist = cdist(peaks, peaks)
    pairs = set()
    for i, row in enumerate(dist):
        for j in np.argsort(row)[1:8]:
            pairs.add((min(i, j), max(i, j)))
    if n >= 3 and np.linalg.matrix_rank(peaks - peaks[0]) == 2:
        for i, j, k in Delaunay(peaks).simplices:
            for u, v in ((i, j), (j, k), (k, i)):
                pairs.add((min(u, v), max(u, v)))
    tree = minimum_spanning_tree(dist).tocoo()
    mst = [(min(i, j), max(i, j)) for i, j in zip(tree.row, tree.col)]
    pairs.update(mst)
    pairs = sorted(pairs)
    edge = np.array(pairs, dtype=np.int64)
    start = np.array([pairs.index(e) for e in mst], dtype=np.int64)
    length = dist[edge[:, 0], edge[:, 1]]
    inv = np.divide(2 / (n * (n - 1)), dist, where=dist > 0, out=np.zeros_like(dist))
    catch = []
    for u, v in pairs:
        vec = peaks[v] - peaks[u]
        delta = people[:, :2] - peaks[u]
        t = np.clip(delta @ vec / (vec @ vec), 0, 1)
        q = delta - t[:, None] * vec
        catch.append(np.flatnonzero(np.sum(q*q, axis=1) < .999))
    counts = np.cumsum([0] + [len(c) for c in catch])
    return inv, edge, length, people[:, 2] / people[:, 2].sum(), counts, np.concatenate(catch), start


def as_network(nodes, links, n):
    return {"nodes": np.asarray(nodes).tolist(), "links": np.asarray(links).tolist(), "peaks": list(range(n))}


def solve(city):
    peaks, people = np.asarray(city["peaks"], float), np.asarray(city["people"], float)
    n = len(peaks)
    target, direct, cut, price = service_plan(people, peaks)
    data = candidates(peaks, people)
    people[:, 2] = data[3]
    best = math.inf
    # Each restart prices coverage differently. Select on the actual routed graph,
    # not on the straight-line relaxation used during annealing.
    for trial, fraction in enumerate((.31, .44, .52, .61, .73, .54, .46, .57)):
        seed = 479 + trial
        start = data[-1] if trial < 5 else elite
        pick = anneal(*data[:-1], start, 200000, seed, direct, cut, price*fraction, target,
                      1.9 if trial < 5 else .65)
        nodes, links, count = bend(peaks, data[1][pick], people, price, direct, cut, target, seed)
        nodes, links = grow(nodes, links, people, count, target)
        nodes, links = polish(nodes, links, n, people, target, seed)
        length, det, weak, covered = audit(nodes, links, n, people)
        merit = (length + 600*max(0, det-direct-.025)
                 + 2*max(0, weak-(cut+.003)*length) + 2000*max(0, target-covered))
        if merit < best:
            best = merit
            elite = pick
            network = as_network(nodes, links, n)
    return network


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = solve(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f, separators=(",", ":"))
