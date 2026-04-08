import math
import random
from pathlib import Path
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data

try:
    import tsplib95
except Exception:  # pragma: no cover
    tsplib95 = None

def dense_edge_attr_to_sparse(edge_attr_dense: torch.Tensor):
    """
    Convert dense edge_attr [N, N, F] into:
      - edge_index [2, E]
      - edge_attr [E, F]
    Excludes self-loops.
    """
    n = edge_attr_dense.size(0)

    src = []
    dst = []
    feats = []

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            src.append(i)
            dst.append(j)
            feats.append(edge_attr_dense[i, j])

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.stack(feats, dim=0)  # [E, F]
    return edge_index, edge_attr

def euclidean_distance_matrix(coords: torch.Tensor) -> torch.Tensor:
    diff = coords[:, None, :] - coords[None, :, :]
    return torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-12)


def tour_to_adj(tour: Sequence[int]) -> torch.Tensor:
    n = len(tour)
    adj = torch.zeros((n, n), dtype=torch.long)
    for i in range(n):
        a = int(tour[i])
        b = int(tour[(i + 1) % n])
        adj[a, b] = 1
        adj[b, a] = 1
    return adj


def make_edge_features(dist, in_tour_adj):
    return F.one_hot(in_tour_adj.long(), num_classes=2).float()


def parse_tsplib_tour(tour_path: str) -> List[int]:
    nodes = []
    in_section = False
    with open(tour_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("TOUR_SECTION"):
                in_section = True
                continue
            if not in_section:
                continue
            if line in {"-1", "EOF"}:
                break
            nodes.extend(int(x) for x in line.split())
    # TSPLIB tours are 1-based.
    return [x - 1 for x in nodes]


def load_tsplib_instance(problem_path: str, tour_path: Optional[str] = None) -> Data:
    if tsplib95 is None:
        raise ImportError("Please install tsplib95: pip install tsplib95")

    problem = tsplib95.load(problem_path)
    n = problem.dimension

    if problem.node_coords is None:
        raise ValueError(
            f"{problem_path} does not expose NODE_COORD_SECTION; this loader currently expects Euclidean TSPLIB instances."
        )

    coords = []
    for i in range(1, n + 1):
        xy = problem.node_coords[i]
        coords.append([float(xy[0]), float(xy[1])])
    coords = torch.tensor(coords, dtype=torch.float)

    dist = euclidean_distance_matrix(coords)

    if tour_path is None:
        raise ValueError(
            f"TSPLIB training/evaluation needs the optimal or reference tour file for {problem_path}."
        )
    tour = parse_tsplib_tour(tour_path)
    adj = tour_to_adj(tour)

    edge_attr_dense = make_edge_features(dist, adj)
    edge_index, edge_attr = dense_edge_attr_to_sparse(edge_attr_dense)

    return Data(
        x=coords,
        edge_index=edge_index,
        edge_attr=edge_attr,
        dist=dist,
        tour=torch.tensor(tour, dtype=torch.long),
        num_nodes=n,
        instance_name=Path(problem_path).stem,
    )


class RandomEuclideanTSPDataset(Dataset):
    """
    Synthetic Euclidean TSP instances.

    If you do not provide an external solver, this dataset uses a nearest-neighbor tour
    followed by 2-opt as a reasonably strong pseudo-label generator. That is suitable
    for getting the pipeline running, but it is NOT the true optimum.
    """

    def __init__(self, num_samples: int, n_nodes: int, seed: int = 1234):
        self.num_samples = num_samples
        self.n_nodes = n_nodes
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Data:
        g = torch.Generator().manual_seed(self.seed + idx)
        coords = torch.rand((self.n_nodes, 2), generator=g)
        dist = euclidean_distance_matrix(coords)
        tour = nearest_neighbor_tour(dist)
        tour = two_opt(tour, dist)
        adj = tour_to_adj(tour)
        edge_attr_dense = make_edge_features(dist, adj)
        edge_index, edge_attr = dense_edge_attr_to_sparse(edge_attr_dense)
    
        return Data(
            x=coords,
            edge_index=edge_index,
            edge_attr=edge_attr,
            dist=dist,
            tour=torch.tensor(tour, dtype=torch.long),
            num_nodes=self.n_nodes,
            instance_name=f"rand_tsp_{self.n_nodes}_{idx}",
        )


class TSPLIBFolderDataset(Dataset):
    """
    Load pairs of *.tsp and *.opt.tour from a folder.
    Example:
        data/tsplib/
            eil51.tsp
            eil51.opt.tour
            berlin52.tsp
            berlin52.opt.tour
    """

    def __init__(self, root: str, names: Optional[Sequence[str]] = None):
        self.root = Path(root)
        if names is None:
            self.problem_paths = sorted(self.root.glob("*.tsp"))
        else:
            self.problem_paths = [self.root / f"{name}.tsp" for name in names]

    def __len__(self) -> int:
        return len(self.problem_paths)

    def __getitem__(self, idx: int) -> Data:
        problem_path = self.problem_paths[idx]
        stem = problem_path.stem
        opt_tour = problem_path.with_suffix(".opt.tour")
        if not opt_tour.exists():
            raise FileNotFoundError(f"Missing optimal tour file: {opt_tour}")
        return load_tsplib_instance(str(problem_path), str(opt_tour))


def nearest_neighbor_tour(dist: torch.Tensor) -> List[int]:
    n = dist.size(0)
    visited = [False] * n
    cur = 0
    tour = [cur]
    visited[cur] = True
    for _ in range(n - 1):
        nxt = None
        nxt_d = float("inf")
        for j in range(n):
            if not visited[j] and dist[cur, j].item() < nxt_d:
                nxt_d = dist[cur, j].item()
                nxt = j
        visited[nxt] = True
        tour.append(nxt)
        cur = nxt
    return tour


def two_opt(tour: List[int], dist: torch.Tensor) -> List[int]:
    def length(route: List[int]) -> float:
        s = 0.0
        n = len(route)
        for i in range(n):
            s += dist[route[i], route[(i + 1) % n]].item()
        return s

    best = list(tour)
    best_len = length(best)
    improved = True
    while improved:
        improved = False
        n = len(best)
        for i in range(1, n - 2):
            for j in range(i + 1, n):
                if j - i == 1:
                    continue
                cand = best[:i] + best[i:j][::-1] + best[j:]
                cand_len = length(cand)
                if cand_len + 1e-12 < best_len:
                    best = cand
                    best_len = cand_len
                    improved = True
    return best
