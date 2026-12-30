"""Route and grow a fixed topology through the population field."""
import heapq
import math

import networkx as nx
import numpy as np
from numba import njit
from scipy.spatial import cKDTree


@njit
def segment2(x, y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    px, py = x - ax, y - ay
    t = min(1., max(0., (px*dx + py*dy) / max(dx*dx + dy*dy, 1e-15)))
    return (px - t*dx)**2 + (py - t*dy)**2


@njit
def change(points, count, a, b, delta):
    # A small inset accounts for the scorer's discretization of a track.
    cut = .9974 if (a[0]-b[0])**2 + (a[1]-b[1])**2 < .01 else .9988
    for i in range(len(points)):
        if segment2(points[i, 0], points[i, 1], a[0], a[1], b[0], b[1]) <= cut:
            count[i] += delta


@njit
def cost(x, y, adj, cloud, n, weight, price, slack):
    length = 0.
    for j in range(len(adj)):
        length += weight[j] * math.hypot(adj[j, 0] - x, adj[j, 1] - y)
    served = 0.
    for i in range(n):
        for j in range(len(adj)):
            d2 = (adj[j, 0]-x)**2 + (adj[j, 1]-y)**2
            rad2 = .9974 if d2 < .01 else .9988
            if segment2(cloud[i, 0], cloud[i, 1], x, y, adj[j, 0], adj[j, 1]) <= rad2:
                served += cloud[i, 2]
                break
    return length - min(slack, served) * price


@njit
def improve(u, index, nodes, points, count, weight, price, slack, directions):
    adj = nodes[index]
    center = nodes[u]
    px, py = center[0], center[1]
    mx, my = 0., 0.
    for v in adj:
        change(points, count, center, v, -1)
        mx += v[0] / len(adj)
        my += v[1] / len(adj)
    cloud = np.empty_like(points)
    n = 0
    for i in range(len(points)):
        if count[i] > 0:
            slack -= points[i, 2]
            continue
        for v in adj:
            if segment2(points[i, 0], points[i, 1], px, py, v[0], v[1]) < 8:
                cloud[n] = points[i]
                n += 1
                break
    slack = max(0., slack)
    x, y = px, py
    if price > 1e6:
        here = cost(x, y, adj, cloud, n, weight, 0., 0.)
        slack = min(slack, here - cost(x, y, adj, cloud, n, weight, 1., 1.))
    best = cost(x, y, adj, cloud, n, weight, price, slack)
    for step in (1., .55, .28, .14, .07, .035, .016, .007, .003, .001):
        ax, ay = x, y
        for i in range(-1, len(directions)):
            tx = mx if i < 0 else ax + step * directions[i, 0]
            ty = my if i < 0 else ay + step * directions[i, 1]
            if (tx-px)**2 + (ty-py)**2 > 2.6 or max(abs(tx), abs(ty)) > 30.4:
                continue
            val = cost(tx, ty, adj, cloud, n, weight, price, slack)
            if val < best - 1e-9:
                x, y, best = tx, ty, val
    center[0], center[1] = x, y
    for v in adj:
        change(points, count, center, v, 1)


def make_directions(n):
    angle = np.arange(n) * (2 * math.pi / n)
    return np.column_stack((np.cos(angle), np.sin(angle)))


def usage(nodes, links, n):
    """First-order cost of lengthening each edge under all-pairs shortest paths."""
    g = nx.Graph()
    for a, b in links:
        g.add_edge(a, b, d=math.dist(nodes[a], nodes[b]))
    routes = {}
    det = 0.
    for a in range(n):
        d, paths = nx.single_source_dijkstra(g, a, weight="d")
        for b in range(a):
            w = 2 / (n * (n-1) * math.dist(nodes[a], nodes[b]))
            det += w * d[b]
            path = paths[b]
            for u, v in zip(path, path[1:]):
                routes[u, v] = routes[v, u] = routes.get((u, v), 0.) + w
    return routes, det, sum(g[u][v]["d"] for u, v in nx.bridges(g))


def steiner(peaks, edges, direct, cut):
    """Open a three-way junction at narrow forks, subject to reliability budgets."""
    n = len(peaks)
    nodes = list(peaks)
    links = [tuple(sorted(e)) for e in edges.tolist()]
    _, d, low = usage(nodes, links, n)
    length = sum(math.dist(nodes[a], nodes[b]) for a, b in links)
    proposals = []
    for u, nb in nx.Graph(links).adj.items():
        for v in nb:
            for w in nb:
                if v >= w:
                    continue
                tri = peaks[[u, v, w]]
                a, b = tri[1] - tri[0], tri[2] - tri[0]
                base = np.linalg.norm(a) + np.linalg.norm(b)
                if a @ b < -.25 * np.linalg.norm(a) * np.linalg.norm(b):
                    continue
                p = tri.mean(axis=0)
                for _ in range(20):
                    weights = 1 / np.maximum(.001, np.linalg.norm(p - tri, axis=1))
                    p = (weights @ tri) / weights.sum()
                gain = base - np.sum(np.linalg.norm(p - tri, axis=1))
                if gain > .07:
                    proposals.append((-gain, u, v, w, p))
    for neg, u, v, w, p in sorted(proposals):
        e1, e2 = tuple(sorted((u, v))), tuple(sorted((u, w)))
        if e1 not in links or e2 not in links:
            continue
        trial = [e for e in links if e != e1 and e != e2] + [(i, len(nodes)) for i in (u, v, w)]
        _, td, tlow = usage(nodes + [p], trial, n)
        if tlow > max(low, cut * (length + neg)) + .01 or td > max(d, direct) + .001:
            continue
        if neg + 145 * (td - d) > 0:
            continue
        nodes.append(p)
        links = trial
        length, d, low = length + neg, td, tlow
    return nodes, links


def bend(peaks, edges, points, price, direct, cut, target, seed):
    n = len(peaks)
    nodes, core = steiner(peaks, edges, direct+.03, cut+.003)
    traffic, det, low = usage(nodes, core, n)
    neighbors = [[] for _ in nodes]
    weight = [[] for _ in nodes]
    links = []
    count = np.zeros(len(points), dtype=np.int64)
    for u, v in core:
        a, b = nodes[u], nodes[v]
        size = max(2, round(math.dist(a, b) / 1.9))
        last = u
        for j in range(1, size+1):
            nxt = v
            if j < size:
                nxt = len(nodes)
                nodes.append(a + (b-a) * (j / size))
                neighbors.append([])
                weight.append([])
            for i, k in [(last, nxt), (nxt, last)]:
                neighbors[i].append(k)
                weight[i].append(1 + 180 * traffic.get((u, v), 0.))
            links.append((last, nxt))
            change(points, count, nodes[last], nodes[nxt], 1)
            last = nxt
    nodes = np.array(nodes)
    neighbors = [np.array(v) for v in neighbors]
    weight = [np.array(v) for v in weight]
    directions = make_directions(16)
    rng = np.random.default_rng(seed)
    for factor in (.70, 1., 1.18, 1.25, 1.25, 1.25):
        for u in rng.permutation(np.arange(n, len(nodes))):
            improve(u, neighbors[u], nodes, points, count, weight[u], price * factor, target, directions)
    return nodes, links, count


@njit
def best_ray(p, close, pop, count, directions, deficit):
    # A ray picks up a whole cell as soon as its tip enters the cell's unit disc.
    # Sort those entry events to evaluate all useful branch lengths at once.
    sizes = np.empty(len(close))
    gains = np.empty(len(close))
    best, bx, by = 0., p[0], p[1]
    for ray in directions:
        dx, dy = ray[0], ray[1]
        n = 0
        for i in close:
            if count[i] > 0:
                continue
            x, y = pop[i, 0] - p[0], pop[i, 1] - p[1]
            s, w = x*dx + y*dy, x*dy - y*dx
            if s <= 0 or w*w > .9987:
                continue
            depth = max(.105, s - math.sqrt(.9987 - w*w))
            if max(abs(p[0]+dx*depth), abs(p[1]+dy*depth)) > 30.45:
                continue
            j = n
            while j and sizes[j-1] > depth:
                sizes[j] = sizes[j-1]
                gains[j] = gains[j-1]
                j -= 1
            sizes[j], gains[j] = depth, pop[i, 2]
            n += 1
        served = 0.
        for i in range(n):
            served += gains[i]
            val = min(deficit, served) / (sizes[i] + .11)
            if val > best:
                best, bx, by = val, p[0] + dx*sizes[i], p[1] + dy*sizes[i]
            if served >= deficit:
                break
    return best, bx, by


def grow(nodes, links, points, count, target):
    """Lazy best-first cut-ins. After a branch grows, only its own anchors are new."""
    deficit = target - points[count > 0, 2].sum()
    if deficit <= 0:
        return nodes, links
    ygrid = np.unique(points[:, 1])
    tree = cKDTree(points[:, :2])
    directions = make_directions(24)
    nodes = list(nodes)
    tracks = list(links)
    splits = [[] for _ in tracks]
    anchors = []
    queue = []

    def add_track(k):
        a, b = (nodes[i] for i in tracks[k])
        cuts = list(np.linspace(0, 1, math.ceil(math.dist(a, b) / .85)+1))
        if abs(b[1] - a[1]) > .01:
            cuts.extend(t for t in (ygrid-a[1]) / (b[1]-a[1]) if 0 < t < 1)
        for t in sorted(cuts):
            p = a + t*(b-a)
            near = np.asarray(tree.query_ball_point(p, 11), dtype=np.int64)
            value, x, y = best_ray(p, near, points, count, directions, deficit)
            if value > 0:
                heapq.heappush(queue, (-value, len(anchors)))
                anchors.append((p, near, k, t))

    for i in range(len(tracks)):
        add_track(i)
    while deficit > 1e-10 and queue:
        _, index = heapq.heappop(queue)
        p, near, k, t = anchors[index]
        value, x, y = best_ray(p, near, points, count, directions, deficit)
        if value <= 0:
            continue
        if queue and value < -.999 * queue[0][0]:
            heapq.heappush(queue, (-value, index))
            continue
        if t == 0 or t == 1:
            base = tracks[k][int(t)]
        else:
            base = len(nodes)
            splits[k].append((t, base))
            nodes.append(p)
        tracks.append((base, len(nodes)))
        splits.append([])
        nodes.append(np.array([x, y]))
        change(points, count, p, nodes[-1], 1)
        deficit = target - points[count > 0, 2].sum()
        if deficit > 0:
            add_track(len(tracks) - 1)
    links = []
    for (u, v), extra in zip(tracks, splits):
        chain = [u] + [q for _, q in sorted(extra)] + [v]
        links.extend(zip(chain, chain[1:]))
    return np.asarray(nodes), links


def polish(nodes, links, n, points, target, seed):
    """Shorten spurs and smooth curves without giving up required catchments."""
    count = np.zeros(len(points), dtype=np.int64)
    neighbors = [[] for _ in nodes]
    for u, v in links:
        change(points, count, nodes[u], nodes[v], 1)
        neighbors[u].append(v)
        neighbors[v].append(u)
    neighbors = [np.array(v) for v in neighbors]
    directions = make_directions(12)
    rng = np.random.default_rng(seed)
    for _ in range(3):
        for u in rng.permutation(np.arange(n, len(nodes))):
            improve(u, neighbors[u], nodes, points, count, np.ones(len(neighbors[u])),
                    1e7, target, directions)
    return nodes, links


def audit(nodes, links, n, points):
    """Only bridges separating two terminals matter; remove dangling feeders first."""
    count = np.zeros(len(points), dtype=np.int64)
    g = nx.Graph()
    length = 0.
    for u, v in links:
        change(points, count, nodes[u], nodes[v], 1)
        d = math.dist(nodes[u], nodes[v])
        g.add_edge(u, v, d=d)
        length += d
    leaves = [i for i in g if i >= n and g.degree(i) == 1]
    while leaves:
        i = leaves.pop()
        j = next(iter(g[i]))
        g.remove_node(i)
        if j >= n and g.degree(j) == 1:
            leaves.append(j)
    weak = sum(g[u][v]["d"] for u, v in nx.bridges(g))
    detour = 0.
    for i in range(n):
        d = nx.single_source_dijkstra_path_length(g, i, weight="d")
        for j in range(i):
            detour += d[j] / math.dist(nodes[i], nodes[j])
    return length, detour * 2 / (n*(n-1)), weak, points[count > 0, 2].sum()
