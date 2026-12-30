# Switchyard

**Practice score: 49.7 (5/5).**<br>
I anneal edge swaps to balance track length against coverage, detour and bridge exposure. I then move junctions, bend routes and grow short feeders to pick up unserved residents.<br>
Allowing more single-track branches in dispersed settlements saved the most track by avoiding long backup links to the outskirts.<br>
It may miss cities whose real railway is exceptionally direct or resilient for their population density.

An original deterministic entry for [Beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould).
Run `python entry.py city.json network.json` using the kit dependencies plus `numba==0.61.2`. For practice, invoke the kit's `python score.py --run /path/to/entry.py`.

The solver starts with the Euclidean minimum spanning tree. It anneals edge swaps, insertions and deletions on the union of nearby and Delaunay edges. It prices track length, uncovered population, excessive mean route stretch and bridge exposure. A low-link traversal checks connectivity and vulnerability; vertex elimination recovers all terminal distances. All terminals are treated as counted. The three budgets are estimates from population density, size and spread, not values read from the real railway. Large, centrally concentrated settlements receive more redundancy and coverage; a population strongly displaced toward the edge of a partially inhabited box receives less.

The second stage opens shared junctions where tracks leave a peak at narrow angles. It bends the resulting tracks toward residents, penalizing length along the busiest routes. A lazy priority queue then grows short connected feeders, evaluating branches where a new cell first enters their catchment. The last pass shortens the curves and spurs while preserving service. The best of several fixed-seed restarts is selected using the full routed network.

Only the three Python files are needed. No compiler, network access, stored networks, city names or local caches are required. The JIT kernels run in one thread and search for a fixed number of steps. The principal risk is a city with unusually good existing service for its density: neither that railway nor its scoring thresholds are observable.
