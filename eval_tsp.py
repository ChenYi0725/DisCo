from typing import Dict, List

import torch


def tour_length(coords: torch.Tensor, tour: List[int]) -> float:
    total = 0.0
    n = len(tour)
    for i in range(n):
        a = coords[tour[i]]
        b = coords[tour[(i + 1) % n]]
        total += torch.sqrt(torch.sum((a - b) ** 2) + 1e-12).item()
    return total


def adjacency_tour_length(dist: torch.Tensor, tour: List[int]) -> float:
    total = 0.0
    n = len(tour)
    for i in range(n):
        total += dist[tour[i], tour[(i + 1) % n]].item()
    return total


def feasible_tour(tour: List[int], n_nodes: int) -> bool:
    return tour is not None and len(tour) == n_nodes and len(set(tour)) == n_nodes


def evaluate_prediction(pred_tour: List[int], gt_tour: List[int], dist: torch.Tensor) -> Dict[str, float]:
    feasible = feasible_tour(pred_tour, len(gt_tour))
    gt_len = adjacency_tour_length(dist, gt_tour)
    if not feasible:
        return {
            "feasible": 0.0,
            "pred_len": float("inf"),
            "gt_len": gt_len,
            "gap_percent": float("inf"),
        }
    pred_len = adjacency_tour_length(dist, pred_tour)
    gap = (pred_len - gt_len) / max(gt_len, 1e-12) * 100.0
    return {
        "feasible": 1.0,
        "pred_len": pred_len,
        "gt_len": gt_len,
        "gap_percent": gap,
    }
