from typing import List, Optional, Tuple

import torch


def _tour_length(tour: List[int], dist: torch.Tensor) -> float:
    n = len(tour)
    total = 0.0
    for i in range(n):
        total += dist[tour[i], tour[(i + 1) % n]].item()
    return total


def greedy_decode_tour(edge_logits: torch.Tensor, dist: torch.Tensor) -> Optional[List[int]]:
    """
    Decode from predicted edge logits/probabilities.
    edge_logits: [N, N, 2] or [N, N]
    dist: [N, N]
    """
    if edge_logits.dim() == 3:
        edge_scores = torch.softmax(edge_logits, dim=-1)[..., 1]
    else:
        edge_scores = edge_logits

    n = edge_scores.size(0)
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            candidates.append((float(edge_scores[i, j]), i, j))
    candidates.sort(reverse=True)

    parent = list(range(n))
    degree = [0] * n
    selected: List[Tuple[int, int]] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, i, j in candidates:
        if degree[i] >= 2 or degree[j] >= 2:
            continue
        if find(i) == find(j) and len(selected) < n - 1:
            continue
        selected.append((i, j))
        degree[i] += 1
        degree[j] += 1
        union(i, j)
        if len(selected) == n:
            break

    if len(selected) != n or any(d != 2 for d in degree):
        return None

    adj = [[] for _ in range(n)]
    for i, j in selected:
        adj[i].append(j)
        adj[j].append(i)

    tour = [0]
    prev = -1
    cur = 0
    for _ in range(n - 1):
        nxts = adj[cur]
        if len(nxts) != 2:
            return None
        nxt = nxts[0] if nxts[0] != prev else nxts[1]
        if nxt in tour:
            return None
        tour.append(nxt)
        prev, cur = cur, nxt

    if 0 not in adj[cur]:
        return None
    return tour


def two_opt_improve(tour: List[int], dist: torch.Tensor) -> List[int]:
    best = list(tour)
    best_len = _tour_length(best, dist)
    improved = True
    while improved:
        improved = False
        n = len(best)
        for i in range(1, n - 2):
            for j in range(i + 1, n):
                if j - i == 1:
                    continue
                cand = best[:i] + best[i:j][::-1] + best[j:]
                cand_len = _tour_length(cand, dist)
                if cand_len + 1e-12 < best_len:
                    best = cand
                    best_len = cand_len
                    improved = True
    return best
