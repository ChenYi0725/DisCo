import argparse
import warnings
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric import seed_everything

from loader.load_tsp_data import RandomEuclideanTSPDataset, TSPLIBFolderDataset
from forward_diff import ForwardDiffusion
from digress_models import GraphTransformer
from models import MPNN
from losses import CELoss
from sampling import TauLeaping
from auxiliary_features import AuxFeatures
from utils import to_dense, add_mask_idx
from decode_tsp import greedy_decode_tour, two_opt_improve
from eval_tsp import evaluate_prediction

warnings.filterwarnings("ignore")

seed = 1234
seed_everything(seed)

parser = argparse.ArgumentParser()

# General
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--device', type=str, default='0')
parser.add_argument('--dataset', type=str, default='random_euclidean', choices=['random_euclidean', 'tsplib'])
parser.add_argument('--tsplib_root', type=str, default='data/tsplib')
parser.add_argument('--graph_size', type=int, default=20)
parser.add_argument('--train_size', type=int, default=10000)
parser.add_argument('--val_size', type=int, default=512)
parser.add_argument('--test_size', type=int, default=512)
parser.add_argument('--backbone', type=str, default='GT', choices=['MPNN', 'GT'])
parser.add_argument('--BAR', type=int, default=1)

# Diffusion
parser.add_argument('--diff_type', type=str, default='marginal', choices=['uniform', 'marginal'])
parser.add_argument('--min_time', type=float, default=0.01)
parser.add_argument('--sampling_steps', type=int, default=50)
parser.add_argument('--beta', type=float, default=2.0)
parser.add_argument('--alpha', type=float, default=0.8)

# Model
parser.add_argument('--lr', type=float, default=2e-4)
parser.add_argument('--wd', type=float, default=5e-12)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--n_layers', type=int, default=5)
parser.add_argument('--n_dim', type=int, default=128)
parser.add_argument('--cycle_fea', type=int, default=0)
parser.add_argument('--eigen_fea', type=int, default=0)
parser.add_argument('--rwpe_fea', type=int, default=0)
parser.add_argument('--global_fea', type=int, default=0)

# CO-specific
parser.add_argument('--degree_loss_weight', type=float, default=0.1)
parser.add_argument('--decode_with_2opt', type=int, default=1)
args = parser.parse_args()


device = 'cpu' if args.device == 'cpu' else 'cuda:' + args.device
BAR = args.BAR == 1
cycle_fea = args.cycle_fea == 1
edge_eigen_fea = args.eigen_fea == 1
rwpe_fea = args.rwpe_fea == 1
global_fea = args.global_fea == 1
aux_feas = [cycle_fea, edge_eigen_fea, rwpe_fea, global_fea]


def build_datasets():
    if args.dataset == 'random_euclidean':
        train_set = RandomEuclideanTSPDataset(args.train_size, args.graph_size, seed=1234)
        val_set = RandomEuclideanTSPDataset(args.val_size, args.graph_size, seed=4321)
        test_set = RandomEuclideanTSPDataset(args.test_size, args.graph_size, seed=9999)
    else:
        full = TSPLIBFolderDataset(args.tsplib_root)
        if len(full) < 3:
            raise ValueError('TSPLIB mode expects at least 3 instances in the folder.')
        n_train = max(1, int(0.7 * len(full)))
        n_val = max(1, int(0.15 * len(full)))
        n_test = len(full) - n_train - n_val
        train_set, val_set, test_set = torch.utils.data.random_split(
            full,
            [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(1234),
        )
    return train_set, val_set, test_set


def split_edge_label(edge_attr: torch.Tensor):
    """
    edge_attr layout from loader:
      [:, :, 0]   normalized distance feature
      [:, :, 1:]  one-hot edge class labels
    """
    edge_feat = edge_attr[..., :1]
    edge_label = edge_attr[..., 1:]
    return edge_feat, edge_label


train_loss = CELoss
train_set, val_set, test_set = build_datasets()
train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
valid_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

# TSP-specific meanings
n_node_type = 2   # x coordinate + y coordinate (continuous features projected by model input mlp)
n_edge_type = 2   # 0: not in tour, 1: in tour
max_n_nodes = args.graph_size if args.dataset == 'random_euclidean' else max(d.num_nodes for d in train_set)

E_marginal = torch.tensor([0.85, 0.15]).float().to(device)
X_marginal = torch.tensor([0.5, 0.5]).float().to(device)  # placeholder, node diffusion is disabled

add_auxiliary_feature = AuxFeatures(aux_feas, max_n_nodes)
diffuser = ForwardDiffusion(
    n_node_type,
    n_edge_type,
    forward_type=args.diff_type,
    node_marginal=X_marginal,
    edge_marginal=E_marginal,
    device=device,
    time_exponential=args.beta,
    time_base=args.alpha,
)
# Critical change for TSP: node coordinates are conditions, not diffusion targets.
diffuser.diffuse_node = False




example_data = next(iter(train_loader)).to(device)
#
print(example_data)
print("x:", getattr(example_data, "x", None))
print("edge_index:", getattr(example_data, "edge_index", None))
print("edge_attr:", getattr(example_data, "edge_attr", None))
#

X0_dense, E0_dense_all, node_mask = to_dense(example_data)
E0_dense = E0_dense_all[..., 1:]
E_dist_feat = E0_dense_all[..., :1]
X_t, E_t_aux, y_t = add_auxiliary_feature(X0_dense, E0_dense, node_mask)
E_t = torch.cat([E_t_aux, E_dist_feat], dim=-1)

input_dims = {'X': X_t.shape[-1], 'E': E_t.shape[-1], 'y': y_t.shape[-1] + 1}
output_dims = {'X': 0, 'E': n_edge_type, 'y': 0}

if args.backbone == 'GT':
    hidden_mlp_dims = {'X': 128, 'E': 64, 'y': 128}
    hidden_dims = {'dx': 256, 'de': 64, 'dy': 64, 'n_head': 8, 'dim_ffX': 256, 'dim_ffE': 64, 'dim_ffy': 256}
    model = GraphTransformer(
        n_layers=args.n_layers,
        input_dims=input_dims,
        hidden_mlp_dims=hidden_mlp_dims,
        hidden_dims=hidden_dims,
        output_dims=output_dims,
    ).to(device)
elif args.backbone == 'MPNN':
    model = MPNN(
        n_layers=args.n_layers,
        input_dims=input_dims,
        hidden_dims=args.n_dim,
        output_dims=output_dims,
    ).to(device)
else:
    raise ValueError(f'Unsupported backbone: {args.backbone}')

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, amsgrad=True, weight_decay=args.wd)
sampler = TauLeaping(
    n_node_type,
    n_edge_type,
    num_steps=args.sampling_steps,
    min_t=args.min_time,
    add_auxiliary_feature=add_auxiliary_feature,
    device=device,
    BAR=BAR,
)


def count_parameters(m) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


print('============= TSP Settings =============')
print(f'Dataset: {args.dataset}')
print(f'Graph size: {args.graph_size}')
print(f'Batch size: {args.batch_size}')
print(f'Epochs: {args.epochs}')
print(f'Device: {device}')
print(f'Backbone: {args.backbone}')
print(f'Parameters: {count_parameters(model)}')
print(f'Edge marginal: {E_marginal.tolist()}')
print('Node diffusion disabled: True')
print()


def prepare_inputs(batch):
    batch = batch.to(device)

    X_0, E_0, node_mask = to_dense(batch)   # E_0 should already be [B,N,N,2]
    ts = torch.rand((E_0.shape[0],), device=device) * (1.0 - args.min_time) + args.min_time

    _, E_t_idx = diffuser.forward_diffusion(None, E_0, ts)
    E_t_one_hot = F.one_hot(E_t_idx, num_classes=n_edge_type).float()

    X_in, E_in, y_t = add_auxiliary_feature(X_0, E_t_one_hot, node_mask)
    y_t = torch.cat([y_t, ts.unsqueeze(-1)], dim=-1)

    return X_0, E_0, X_in, E_in, y_t, node_mask, ts



def compute_loss(pred_E_0, E_0, node_mask):
    """
    pred_E_0: [B, N, N, 2]
    E_0:      [B, N, N, 2]
    node_mask:[B, N]
    """
    E_0_idx = torch.argmax(E_0, dim=-1).long()   # [B, N, N]

    # 有效邊：兩端節點都存在，且不是 self-loop
    edge_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)   # [B, N, N]
    diag_mask = torch.eye(E_0_idx.size(1), dtype=torch.bool, device=E_0_idx.device).unsqueeze(0)
    edge_mask = edge_mask & (~diag_mask)

    pred_flat = pred_E_0[edge_mask]   # [M, 2]
    target_flat = E_0_idx[edge_mask]  # [M]

    loss = F.cross_entropy(pred_flat, target_flat)

    pred_label = pred_flat.argmax(dim=-1)
    acc = (pred_label == target_flat).float().mean()

    return loss, acc.item(), edge_mask.sum().item()



def train_epoch(loader):
    model.train()
    losses = []
    
    for batch in loader:
        _, E_0, X_in, E_in, y_t, node_mask, _ = prepare_inputs(batch)
        _, pred_E_0 = model(X_in, E_in, y_t, node_mask)
        loss, _, _ = compute_loss(pred_E_0, E_0, node_mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print("finish train batch")
    return float(np.mean(losses)) if losses else float('nan')


@torch.no_grad()
def evaluate_loader(loader):
    model.eval()
    losses = []
    gaps = []
    feasibles = []

    for batch in loader:
        X_0, E_0, X_in, E_in, y_t, node_mask, _ = prepare_inputs(batch)
        batch = batch.to(device)

        _, pred_E_0 = model(X_in, E_in, y_t, node_mask)
        loss, _, _ = compute_loss(pred_E_0, E_0, node_mask)
        losses.append(loss.item())

        pred_idx = torch.argmax(pred_E_0, dim=-1)
        bs = pred_idx.size(0)

        for b in range(bs):
            n = int(node_mask[b].sum().item())

            logits_b = pred_E_0[b, :n, :n]

            coords = X_0[b, :n]
            dist_b = torch.cdist(coords, coords)

            gt_tour = batch.tour[b] if batch.tour.dim() > 1 else batch.tour
            gt_tour = gt_tour[:n].tolist()

            pred_tour = greedy_decode_tour(logits_b, dist_b)

            if pred_tour is not None and args.decode_with_2opt == 1:
                pred_tour = two_opt_improve(pred_tour, dist_b)

            metrics = evaluate_prediction(pred_tour, gt_tour, dist_b)

            gaps.append(metrics['gap_percent'])
            feasibles.append(metrics['feasible'])

    finite_gaps = [g for g in gaps if np.isfinite(g)]
    return {
        'loss': float(np.mean(losses)) if losses else float('nan'),
        'gap_percent': float(np.mean(finite_gaps)) if finite_gaps else float('inf'),
        'feasible_rate': float(np.mean(feasibles)) if feasibles else 0.0,
    }


best_val_gap = float('inf')
for epoch in range(1, args.epochs + 1):
    train_loss_value = train_epoch(train_loader)
    val_metrics = evaluate_loader(valid_loader)
    print(
        f"Epoch {epoch:03d} | train_loss={train_loss_value:.4f} | "
        f"val_loss={val_metrics['loss']:.4f} | val_gap={val_metrics['gap_percent']:.3f}% | "
        f"val_feasible={val_metrics['feasible_rate']:.3f}"
    )
    if val_metrics['gap_percent'] < best_val_gap:
        best_val_gap = val_metrics['gap_percent']
        torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch}, 'best_tsp_model.pt')

print('\n===== Test =====')
test_metrics = evaluate_loader(test_loader)
print(test_metrics)
