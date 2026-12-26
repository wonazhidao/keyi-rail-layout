"""Build a short urban rail network from population cells and peak coordinates."""

import json
import math
import sys
import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, floyd_warshall

# Leave some room for the finite sampling interval of the one-km test.
R = 0.99935


def targets(cells, distances):
    """Allocate coverage and redundancy from the shape of the catchment."""
    z = cells[:, 2]
    total = z.sum()
    # Share of residents in the densest 300 square kilometres.
    # Neighbours on the same raster row estimate longitudinal resolution.
    rows = np.diff(cells[:, :2], axis=0)
    dx = rows[(abs(rows[:, 1]) < 0.0001) & (rows[:, 0] > 0.2), 0]
    area = (0.927 * np.median(dx)) if len(dx) else 1.0
    compact = np.sort(z)[-max(1, round(300 / area)) :].sum() / total
    outer = np.quantile((distances < 3) @ z, 0.10)
    support = np.clip((total - 2.85e6) / 4.0e6, 0.0, 1.0)
    people = np.clip(
        0.525 + 0.181 * support + 0.96 * max(compact - 0.55, 0) + 0.069 * min(1.0, outer / 28000),
        0.535,
        0.748,
    )
    bridges = 0.017 + 0.33 * np.exp(-((outer / 18100) ** 2)) * (1 - 0.38 * support)
    detour = 1.498 - 0.093 * support - 0.092 * min(1.0, outer / 30000)
    return float(people), float(bridges), float(detour)


def distance_segment(x, a, b):
    """Squared point-to-segment distance, with broadcastable x, a and b."""
    vx, vy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    wx, wy = x[..., 0] - a[..., 0], x[..., 1] - a[..., 1]
    f = np.clip((wx * vx + wy * vy) / np.maximum(vx * vx + vy * vy, 1.0e-16), 0.0, 1.0)
    return (wx - f * vx) ** 2 + (wy - f * vy) ** 2


def pair_stats(peaks, weights, ed, lengths, split=False):
    """Score the graph and build the sum of bridge lengths between every pair."""
    n = len(peaks)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(ed)
    d = np.zeros((n, n))
    for u, v in ed:
        d[u, v] = d[v, u] = lengths[u, v]
    d = floyd_warshall(d, directed=False)
    if not split and not np.isfinite(d).all():
        return None
    cut = np.zeros_like(d)
    fragile = 0.0
    for a, b in list(nx.bridges(graph)):
        if split:
            fragile += lengths[a, b]
            continue
        graph.remove_edge(a, b)
        part = np.zeros(n, dtype=bool)
        part[list(nx.node_connected_component(graph, a))] = True
        graph.add_edge(a, b)
        cut += lengths[a, b] * (part[:, None] != part)
        fragile += lengths[a, b]
    avg = math.inf if split else float((weights * d).sum())
    return d, avg, cut, fragile, sum(lengths[u, v] for u, v in ed)


def skeleton(P, X, z, near, goals, bias, change):
    """Start with a tree, then repair detours and protect single points of failure."""
    n = len(P)
    _, bgoal, dgoal = goals
    sep = cdist(P, P)
    reach = (near < 2.6) @ z
    prob = 0.45 + 0.55 * np.minimum(1.0, np.sqrt(reach / max(np.median(reach), 1e-9)))
    weights = np.outer(prob, prob)
    np.fill_diagonal(weights, 0)
    weights = weights / weights.sum() / np.maximum(sep, 0.001)
    # Small bias for links crossing populated areas.
    pairs = set()
    for i in range(n):
        for j in np.argsort(sep[i], kind="stable")[1:11]:
            pairs.add(tuple(sorted((i, int(j)))))
    a0 = minimum_spanning_tree(sep).tocoo()
    pairs.update(tuple(sorted((int(a), int(b)))) for a, b in zip(a0.row, a0.col))
    pairs = sorted(pairs)
    hit = {}
    adjusted = np.zeros_like(sep)
    core = near.min(0) <= R
    for u, v in pairs:
        possible = np.flatnonzero((near[u] + near[v] <= sep[u, v] + 2.001) & ~core)
        ids = possible[distance_segment(X[possible], P[u], P[v]) <= R**2]
        hit[u, v] = ids
        adjusted[u, v] = adjusted[v, u] = sep[u, v] / (
            1 + min(0.47, bias * z[ids].sum() / sep[u, v])
        )
    seed = minimum_spanning_tree(adjusted).tocoo()
    ed = sorted(tuple(sorted((int(a), int(b)))) for a, b in zip(seed.row, seed.col))
    served = core.copy()
    for e in ed:
        served[hit[e]] = True

    def stats(edges):
        return pair_stats(P, weights, edges, sep)

    for _ in range(n):
        d, avg, cut, frag, total = stats(ed)
        excess, loss = max(0, avg - dgoal), max(0, frag - bgoal * total)
        if excess < 1e-7 and loss < 1e-7:
            break
        free = [e for e in pairs if e not in ed]
        if not free:
            break
        u, v = np.asarray(free).T
        cost = sep[u, v]
        via = d[u, :, None] + cost[:, None, None] + d[v, None, :]
        saved = np.maximum(d - np.minimum(via, via.transpose(0, 2, 1)), 0.0)
        gain = np.minimum(np.einsum("kij,ij->k", saved, weights), excess)
        loops = np.minimum(cut[u, v], loss)
        people = z * ~served
        area = np.array([people[hit[e]].sum() for e in free])
        merit = (gain * 250 + loops * 0.84 + area * (60 + 2 * bias)) / cost
        merit[(loops < 0.00001) & (gain < 0.00001)] = -1
        idx = int(np.argmax(merit))
        if merit[idx] < 0:
            break
        ed.append(free[idx])
        served[hit[free[idx]]] = True
    # Test whether a long chord is still needed after later shortcuts.
    for e in sorted(ed, key=lambda e: -sep[e]):
        smaller = [f for f in ed if f != e]
        trial = stats(smaller)
        if trial is not None and trial[1] <= dgoal and trial[3] <= bgoal * trial[4]:
            ed = smaller
    if change > 0:
        ed = reroute(P, X, z, pairs, hit, ed, sep, weights, goals, change)
    return ed, sep, weights


def reroute(P, X, z, pairs, hit, edges, sep, weights, goals, km_value):
    """Swap links to shorten the trunk while retaining its detour and cut budgets."""
    _, bgoal, dgoal = goals
    counts = np.zeros(len(X), np.int32)
    for e in edges:
        counts[hit[e]] += 1
    for _ in range(6):
        changed = False
        for old in sorted(edges, key=lambda e: -sep[e]):
            rest = [e for e in edges if e != old]
            counts[hit[old]] -= 1
            # Only credit residents missed by all the other lines.
            uncovered = z * (counts == 0)
            ref = sep[old] - km_value * uncovered[hit[old]].sum()
            is_bridge = old in cut_edges(edges)
            d, avg, cut, frag, total = pair_stats(P, weights, rest, sep, split=is_bridge)
            if not is_bridge and avg < dgoal and frag <= total * bgoal and ref > 0:
                edges = rest
                changed = True
                continue
            unused = [
                e
                for e in pairs
                if e not in edges
                and (
                    (not np.isfinite(d[e]))
                    if is_bridge
                    else (frag - cut[e] <= bgoal * (total + sep[e]) + 1e-8)
                )
            ]
            if is_bridge:
                unused = [e for e in unused if frag + sep[e] <= bgoal * (total + sep[e]) + 1e-8]
            gain = np.array([ref - sep[e] + km_value * uncovered[hit[e]].sum() for e in unused])
            shortlist = np.argsort(-gain, kind="stable")[:30]
            cand = [unused[i] for i in shortlist if gain[i] > 0.002]
            take = old
            if cand:
                u, v = np.asarray(cand).T
                via = d[u, :, None] + sep[u, v, None, None] + d[v, None, :]
                result = np.minimum(d, np.minimum(via, via.transpose(0, 2, 1)))
                newavg = np.einsum("kij,ij->k", result, weights)
                ok = np.flatnonzero(newavg <= dgoal)
                if len(ok):
                    take = cand[ok[0]]
                    changed = True
            edges = rest + [take]
            counts[hit[take]] += 1
        if not changed:
            break
    return sorted(edges)


def cut_edges(ed):
    g = nx.Graph()
    g.add_edges_from(ed)
    return {tuple(sorted(e)) for e in nx.bridges(g)}


def bend_edges(P, X, z, ed, sep, weights, goals):
    """Bend individual alignments a little to serve otherwise missed homes."""
    counts = np.zeros(len(X), np.int32)
    lengths = sep.copy()
    options = {}
    points = {}
    for e in ed:
        a, b = P[list(e)]
        delta = b - a
        ll = sep[e]
        inside = np.flatnonzero(distance_segment(X, a, b) < (1 + min(1.7, ll * 0.21)) ** 2 + 0.001)
        xx = X[inside]
        base = inside[distance_segment(xx, a, b) <= R**2]
        counts[base] += 1
        normal = np.array([-delta[1], delta[0]]) / ll
        mid = np.array(
            [
                a + f * delta + normal * q
                for f in (0.18, 0.32, 0.5, 0.68, 0.82)
                for q in np.linspace(-min(ll * 0.21, 1.7), min(ll * 0.21, 1.7), 27)
                if abs(q) > 0.01
            ]
        )
        cost = np.linalg.norm(mid - a, axis=1) + np.linalg.norm(mid - b, axis=1) - ll
        valid = (cost < 0.085 * ll) & (abs(mid).max(axis=1) < 30.49)
        mid, cost = mid[valid], cost[valid]
        if not len(mid):
            continue
        first = distance_segment(xx[None, :, :], a, mid[:, None, :])
        last = distance_segment(xx[None, :, :], mid[:, None, :], b)
        options[e] = inside, base, mid, cost, (np.minimum(first, last) <= R**2)
    while options and z[counts > 0].sum() < goals[0]:
        best = 0.0
        choose = None
        for e, (inside, base, _, cost, vis) in options.items():
            counts[base] -= 1
            delta = vis @ ((counts[inside] == 0) * z[inside]) - z[base[counts[base] == 0]].sum()
            counts[base] += 1
            ratio = delta / (cost + 0.047)
            j = np.argmax(ratio)
            if ratio[j] > best:
                best = ratio[j]
                choose = (e, j)
        if choose is None or best < 0.00125:
            break
        e, j = choose
        inside, base, mid, cost, vis = options.pop(e)
        lengths[e] = lengths[e[::-1]] = sep[e] + cost[j]
        if pair_stats(P, weights, ed, lengths)[1] > goals[2] + 0.024:
            lengths[e] = lengths[e[::-1]] = sep[e]
            continue
        points[e] = mid[j]
        counts[base] -= 1
        counts[inside[vis[j]]] += 1
    nodes = P.tolist()
    links = []
    for a, b in ed:
        if (a, b) in points:
            j = len(nodes)
            nodes.append(points[a, b].tolist())
            links.extend([[a, j], [j, b]])
        else:
            links.append([a, b])
    return nodes, links, counts > 0


def join_crossings(nodes, links):
    """Put a junction at a true intersection of two straight tracks."""
    lines = np.asarray(links)
    points = np.asarray(nodes)
    a, b = points[lines[:, 0]], points[lines[:, 1]]
    u, v = np.triu_indices(len(links), 1)

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    x, y, gap = b[u] - a[u], b[v] - a[v], a[v] - a[u]
    den = cross(x, y)
    test = np.abs(den) > 1.0e-8
    den[~test] = 1
    s, t = cross(gap, y) / den, cross(gap, x) / den
    hits = np.flatnonzero(test & (s > 1.0e-6) & (s < 0.999999) & (t > 1.0e-6) & (t < 0.999999))
    if not len(hits):
        return
    split = {}
    for j in hits:
        split.setdefault(u[j], []).append((s[j], len(nodes)))
        split.setdefault(v[j], []).append((t[j], len(nodes)))
        nodes.append((a[u[j]] + s[j] * x[j]).tolist())
    for k, cuts in split.items():
        p, q = links[k]
        between = [i for _, i in sorted(cuts)]
        links[k] = [p, between[0]]
        links.extend([[i, j] for i, j in zip(between, between[1:] + [q])])


def branch_options(X, z, near, src, end, run, x):
    """Look for a branch tip able to cover two adjacent cells at once."""
    from scipy.spatial import cKDTree

    _, nbr = cKDTree(X[near]).query(x, k=min(6, len(near)), distance_upper_bound=1.995)
    if len(near) < 2:
        return src, end, run, np.arange(len(x))
    i, j = np.nonzero(nbr[:, 1:] < len(near))
    if not len(i):
        return src, end, run, np.arange(len(x))
    delta = X[near[nbr[i, j + 1]]] - x[i]
    sq = np.sum(delta * delta, axis=1)
    normal = np.column_stack([-delta[:, 1], delta[:, 0]])
    mid = x[i] + delta * 0.5
    off = (
        np.sqrt(np.maximum(0.0, (R - 0.0001) ** 2 / np.maximum(sq, 1e-10) - 0.25))[:, None]
        * normal
    )
    left, right = mid + off, mid - off
    pick = np.sum((left - src[i]) ** 2, axis=1) < np.sum((right - src[i]) ** 2, axis=1)
    tip = np.where(pick[:, None], left, right)
    cost = np.linalg.norm(tip - src[i], axis=1)
    ok = (cost < 1.8 * run[i] + 0.08) & (cost > 1.0e-4) & (abs(tip).max(axis=1) < 30.48)
    # Work with nearby candidates only. Bound work independently of the city size.
    ids = np.flatnonzero(ok)
    if len(ids) > 95:
        priority = (z[near[nbr[i[ids], j[ids] + 1]]]) / (cost[ids] - run[i[ids]] + 0.03)
        ids = ids[np.argsort(-priority, kind="stable")[:95]]
    mapping = np.r_[np.arange(len(x)), i[ids]]
    return src[mapping], np.vstack((end, tip[ids])), np.r_[run, cost[ids]], mapping


def extend(nodes, links, X, z, covered, target):
    """Connect dense, uncovered neighbourhoods to the trunk by short branches."""
    for _ in range(580):
        if z[covered].sum() >= target:
            break
        left = np.flatnonzero(~covered)
        dense = left[np.argsort(-z[left], kind="stable")[:130]]
        if not len(dense):
            break
        n = np.asarray(nodes)
        left_end, right_end = np.asarray(links).T
        a, b = n[left_end], n[right_end]
        x = X[dense]
        dist = distance_segment(x[:, None, :], a[None, :, :], b[None, :, :])
        where = np.argmin(dist, axis=1)
        v = b[where] - a[where]
        f = np.sum((x - a[where]) * v, axis=1) / np.maximum(np.sum(v * v, axis=1), 1e-12)
        f = np.clip(f, 0, 1)
        src = a[where] + f[:, None] * v
        delta = x - src
        full = np.linalg.norm(delta, axis=1)
        run = np.maximum(full - R + 0.0001, 0.001)
        end = src + delta * (run / np.maximum(full, 1e-10))[:, None]
        # Use a compact shortlist to reduce the cost of scoring branches.
        near = left[np.argsort(-z[left], kind="stable")[:700]]
        src, end, run, mapping = branch_options(X, z, near, src, end, run, x)
        gain = (
            distance_segment(X[near][None, :, :], src[:, None, :], end[:, None, :]) <= R**2
        ) @ z[near]
        k = int(np.argmax(gain / (run + 0.17)))
        which = mapping[k]
        a0, b0 = links[where[which]]
        if f[which] < 1e-8:
            j = a0
        elif f[which] > 1 - 1e-8:
            j = b0
        else:
            j = len(nodes)
            nodes.append(src[k].tolist())
            links[where[which]] = [a0, j]
            links.append([j, b0])
        links.append([j, len(nodes)])
        nodes.append(end[k].tolist())
        fresh = left[distance_segment(X[left], src[k], end[k]) <= R**2]
        if not len(fresh):
            break
        covered[fresh] = True
    return nodes, links


def refine(nodes, links, X, z, n_peaks):
    """Shorten branches and bends while keeping residents near the same tracks."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree

    pts = np.array(nodes)
    u, v = np.array(links).T
    old = pts.copy()
    # Associate each cell with a close segment using its midpoint and half length.
    # Reassign between rounds as the corners move.
    tree = cKDTree(X)

    def match(y, radius):
        a, b = y[u], y[v]
        delta = b - a
        sq = np.sum(delta**2, axis=1)
        neighbours = tree.query_ball_point((a + b) / 2, radius + 0.5 * np.sqrt(sq))
        idx = np.repeat(np.arange(len(u)), [len(group) for group in neighbours])
        cell = np.concatenate(neighbours).astype(int)
        vector = X[cell] - a[idx]
        t = np.clip(np.sum(vector * delta[idx], axis=1) / np.maximum(sq[idx], 1e-18), 0, 1)
        residual = vector - t[:, None] * delta[idx]
        distance = np.sum(residual**2, axis=1)
        best = np.full(len(X), np.inf)
        np.minimum.at(best, cell, distance)
        take = (distance == best[cell]) & (distance <= radius**2)
        return cell[take], idx[take], t[take], best

    def sum2(k, grad):
        return np.column_stack([np.bincount(k, weights=w, minlength=len(pts)) for w in grad.T])

    orig = match(pts, R + 0.00001)[3] <= (R + 0.00001) ** 2
    best_pts = pts.copy()
    best_length = np.linalg.norm(pts[u] - pts[v], axis=1).sum()
    baseline = z[orig].sum()
    for _ in range(5):
        c, edge, ratio, _ = match(pts, 1.0)
        keep = orig[c]
        c, edge, t = c[keep], edge[keep], ratio[keep, None]
        i, j = u[edge], v[edge]

        def energy(x, penalty, pts=pts, i=i, j=j, t=t, c=c):
            pts[n_peaks:] = x.reshape(-1, 2)
            vec = pts[u] - pts[v]
            lengths = np.sqrt((vec * vec).sum(axis=1) + 3.0e-6)
            drv = vec / lengths[:, None]
            delta = (1 - t) * pts[i] + t * pts[j] - X[c]
            excess = np.maximum((delta * delta).sum(axis=1) - 0.9977**2, 0.0)
            force = (2 * penalty * excess)[:, None] * delta
            grad = sum2(u, drv) - sum2(v, drv) + sum2(i, (1 - t) * force) + sum2(j, t * force)
            return lengths.sum() + 0.5 * penalty * np.dot(excess, excess), grad[n_peaks:].ravel()

        for penalty in [55.0, 1800.0]:
            start = pts[n_peaks:].ravel().copy()
            if not len(start):
                break
            res = minimize(
                energy,
                start,
                args=(penalty,),
                method="L-BFGS-B",
                jac=True,
                bounds=[(-30.45, 30.45)] * len(start),
                options={"maxiter": 50, "ftol": 1.0e-10, "maxcor": 6},
            )
            pts[n_peaks:] = res.x.reshape(-1, 2)
        current = match(pts, R)[3] <= R**2
        val = np.linalg.norm(pts[u] - pts[v], axis=1).sum()
        if z[current].sum() >= baseline - 1.0e-7 and val < best_length:
            best_length = val
            best_pts = pts.copy()
        if (orig & ~current).any():
            pts = 0.5 * (pts + old)
    return best_pts.tolist()


def tuck(nodes, links, X, z, covered, target):
    """Give unserved cells small bends in passing tracks before buying new spurs."""
    if z[covered].sum() >= target:
        return
    a, b = np.array(links).T
    coord = np.asarray(nodes)
    supply = np.zeros(len(X), int)
    vicinity = []
    for i, j in links:
        d = distance_segment(X, coord[i], coord[j])
        base = np.flatnonzero(d <= R * R)
        supply[base] += 1
        vicinity.append((np.flatnonzero(d < 2.2**2), base))
    options = []
    for k, (i, j) in enumerate(links):
        p, q = coord[i], coord[j]
        length = math.dist(p, q)
        if length < 0.7:
            continue
        near, base = vicinity[k]
        x = X[near]
        projection = np.clip((x - p) @ (q - p) / length**2, 0, 1)
        line = p + projection[:, None] * (q - p)
        sep = np.linalg.norm(x - line, axis=1)
        need = (sep > R) & (sep < 1.82)
        if not need.any():
            continue
        mid = x[need] + (line[need] - x[need]) * ((R - 0.0001) / sep[need])[:, None]
        cost = np.linalg.norm(p - mid, axis=1) + np.linalg.norm(q - mid, axis=1) - length
        ok = (cost < min(0.44, 0.07 * length)) & (abs(mid).max(axis=1) < 30.49)
        if not ok.any():
            continue
        mid, cost = mid[ok], cost[ok]
        small = (
            np.minimum(
                distance_segment(x[None], p, mid[:, None]),
                distance_segment(x[None], mid[:, None], q),
            )
            <= R**2 + 1.0e-14
        )
        options.append((k, near, base, mid, cost, small))
    room = 0.012 * sum(math.dist(nodes[i], nodes[j]) for i, j in links)
    while options and z[supply > 0].sum() < target and room > 0.00001:
        best = 0.00135
        win = None
        for h, (_, near, base, _, cost, active) in enumerate(options):
            supply[base] -= 1
            gain = active @ ((supply[near] == 0) * z[near]) - z[base[supply[base] == 0]].sum()
            supply[base] += 1
            merit = np.where(cost < room, gain / (0.035 + cost), 0.0)
            j = np.argmax(merit)
            if merit[j] > best:
                best = merit[j]
                win = h, j
        if win is None:
            break
        h, j = win
        k, near, base, mid, cost, active = options.pop(h)
        i0, i1 = links[k]
        links[k] = [i0, len(nodes)]
        links.append([len(nodes), i1])
        nodes.append(mid[j].tolist())
        supply[base] -= 1
        supply[near[active[j]]] += 1
        room -= cost[j]
    covered[:] = supply > 0


def design(city):
    """Try several ways of pricing coverage, then tighten the shortest layout."""
    cells = np.asarray(city["people"], float)
    P = np.asarray(city["peaks"], float)
    X = cells[:, :2]
    z = cells[:, 2] / cells[:, 2].sum()
    near = cdist(P, X)
    goals = targets(cells, near)
    choices = []
    for bias, change in [(0, 0), (0, 95), (56, 210), (92, 0), (125, 350), (230, 710)]:
        ed, sep, weights = skeleton(P, X, z, near, goals, bias, change)
        nodes, links, covered = bend_edges(P, X, z, ed, sep, weights, goals)
        tuck(nodes, links, X, z, covered, goals[0])
        join_crossings(nodes, links)
        nodes, links = extend(nodes, links, X, z, covered, goals[0])
        length = sum(math.dist(nodes[a], nodes[b]) for a, b in links)
        choices.append((length + 1800 * max(0.0, goals[0] - z[covered].sum()), nodes, links))
    _, nodes, links = min(choices, key=lambda x: x[0])
    nodes = refine(nodes, links, X, z, len(P))
    join_crossings(nodes, links)
    return dict(nodes=nodes, links=links, peaks=list(range(len(P))))


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as source:
        result = design(json.load(source))
    with open(sys.argv[2], "w", encoding="utf8") as dest:
        json.dump(result, dest, separators=(",", ":"))
