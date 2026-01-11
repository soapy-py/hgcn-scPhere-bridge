"""Train VAE encoder -> (H)GCN -> VAE decoder on per-spot Xenium batches.

This is a minimal end-to-end training loop. Replace constants and data wiring
once dataset shapes and preprocessing are finalized.
"""

import argparse
import math
import random

import numpy as np
import torch

from hgcn_sphere_bridge.xenium_loader import XVHE
from hgcn_sphere_bridge.vae_sp_gcn import VAESPGCN, DEFAULT_N_SP_GENES


def build_knn_adj(coords: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Build a dense kNN adjacency matrix from 2D coordinates."""
    n = coords.shape[0]
    if n == 0:
        return torch.zeros((0, 0), dtype=torch.float32)
    dists = torch.cdist(coords, coords)
    knn = torch.topk(dists, k=min(k + 1, n), largest=False).indices
    adj = torch.zeros((n, n), dtype=torch.float32)
    for i in range(n):
        adj[i, knn[i]] = 1.0
    adj = torch.maximum(adj, adj.t())
    adj.fill_diagonal_(1.0)
    return normalize_adj(adj)


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    rowsum = adj.sum(dim=1, keepdim=True)
    return adj / (rowsum + 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--graph-type", default="HGCN", choices=["GCN", "HGCN"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset = XVHE(batch=args.batch, sample=args.sample, root=args.root, img_size=args.img_size)

    # TODO: Replace fixed sp/sp_mask wiring once spatial grid conventions are defined.
    model = None
    optimizer = None

    for epoch in range(args.epochs):
        model_loss = 0.0
        model_count = 0
        for idx in range(len(dataset)):
            he_patch, visium_spot, cell_coords, xenium_cells = dataset[idx]
            if xenium_cells.shape[0] == 0:
                continue

            x = torch.tensor(xenium_cells, dtype=torch.float32, device=device)
            coords = torch.tensor(cell_coords, dtype=torch.float32, device=device)
            adj = build_knn_adj(coords, k=args.k).to(device)

            sp = coords
            sp_mask = torch.ones((sp.shape[0], DEFAULT_N_SP_GENES), dtype=torch.float32, device=device)

            if model is None:
                model = VAESPGCN(
                    n_gene=x.shape[1],
                    sp=sp.detach().cpu().numpy(),
                    sp_mask=sp_mask.detach().cpu().numpy(),
                    graph_type=args.graph_type,
                ).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

            model.train()
            optimizer.zero_grad()
            out = model(x, adj)
            loss = out["loss"]
            loss.backward()
            optimizer.step()

            model_loss += float(loss.item())
            model_count += 1

        if model_count:
            avg_loss = model_loss / model_count
            print(f"Epoch {epoch}: loss={avg_loss:.4f}")


if __name__ == "__main__":
    main()
