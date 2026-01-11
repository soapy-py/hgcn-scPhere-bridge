"""VAE-SP + GCN bridge model (PyTorch).

Encodes gene counts with a VAE encoder, passes latent embeddings through a GCN,
and decodes with a VAE decoder. Includes spatial loss from scPhere VAE-SP.
"""

import math
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from hgcn import manifolds
from hgcn.layers import hyp_layers
from hgcn.layers.layers import GraphConvolution


EPS = 1e-6
MAX_SIGMA_SQUARE = 1e10
Z_DIM = 2  # Fixed latent size for now; make configurable after integration stabilizes.
# TODO: Replace the constants below with dataset-derived values once data wiring is defined.
DEFAULT_N_SP_GENES = 11
DEFAULT_DIST_THRESHOLD = 0.15
DEFAULT_SP_GENE_THRESHOLD = 3.0
DEFAULT_DIST_NEG_WEIGHT = 100000.0


def log_likelihood_nb(x, mu, sigma, eps=1e-16):
    log_mu_sigma = torch.log(mu + sigma + eps)
    ll = (
        torch.lgamma(x + sigma)
        - torch.lgamma(sigma)
        - torch.lgamma(x + 1)
        + sigma * torch.log(sigma + eps)
        - sigma * log_mu_sigma
        + x * torch.log(mu + eps)
        - x * log_mu_sigma
    )
    return ll.sum(dim=-1)


def _make_mlp(in_dim, layer_dims, activation):
    layers = []
    prev_dim = in_dim
    for dim in layer_dims:
        layers.append(nn.Linear(prev_dim, dim))
        layers.append(nn.BatchNorm1d(dim))
        layers.append(_activation_module(activation))
        prev_dim = dim
    return nn.Sequential(*layers)


class _Activation(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def _activation_module(activation):
    if activation is None:
        return nn.Identity()
    if isinstance(activation, nn.Module):
        return activation
    return _Activation(activation)


class VAEEncoder(nn.Module):
    def __init__(
        self,
        n_gene,
        n_batch,
        z_dim,
        encoder_layers,
        activation,
        batch_invariant,
        observation_dist,
        latent_dist,
    ):
        super().__init__()
        self.n_gene = n_gene
        self.n_batch = n_batch
        self.z_dim = z_dim
        self.batch_invariant = batch_invariant
        self.observation_dist = observation_dist
        self.latent_dist = latent_dist

        in_dim = n_gene
        if not batch_invariant:
            in_dim += sum(n_batch)
        self.mlp = _make_mlp(in_dim, encoder_layers, activation)

        if latent_dist != "normal":
            raise NotImplementedError("Only normal latent is implemented in PyTorch bridge.")
        self.fc_mu = nn.Linear(encoder_layers[-1], z_dim)
        self.fc_var = nn.Linear(encoder_layers[-1], z_dim)

    def forward(self, x, batch_one_hot):
        if self.observation_dist == "nb":
            x = torch.log1p(x)
        if not self.batch_invariant and batch_one_hot is not None:
            x = torch.cat([x, batch_one_hot], dim=1)
        h = self.mlp(x)
        z_mu = self.fc_mu(h)
        z_var = F.softplus(self.fc_var(h))
        return z_mu, z_var


class VAEDecoder(nn.Module):
    def __init__(
        self,
        n_gene,
        n_batch,
        z_dim,
        decoder_layers,
        activation,
        batch_invariant,
        observation_dist,
    ):
        super().__init__()
        self.n_gene = n_gene
        self.n_batch = n_batch
        self.z_dim = z_dim
        self.batch_invariant = batch_invariant
        self.observation_dist = observation_dist

        in_dim = z_dim
        if not batch_invariant:
            in_dim += sum(n_batch)
        self.mlp = _make_mlp(in_dim, decoder_layers, activation)

        self.fc_mu = nn.Linear(decoder_layers[-1], n_gene)
        self.fc_sigma = nn.Linear(decoder_layers[-1], n_gene)

    def forward(self, z, batch_one_hot, library_size):
        if not self.batch_invariant and batch_one_hot is not None:
            z = torch.cat([z, batch_one_hot], dim=1)
        h = self.mlp(z)
        if self.observation_dist == "nb":
            mu = F.softmax(self.fc_mu(h), dim=-1)
            mu = mu * library_size
            sigma = F.softplus(self.fc_sigma(h))
            sigma = sigma.mean(dim=0, keepdim=True)
        else:
            mu = self.fc_mu(h)
            sigma = F.softplus(self.fc_sigma(h))
        sigma = torch.clamp(sigma, EPS, MAX_SIGMA_SQUARE)
        return mu, sigma


class GCNBlock(nn.Module):
    def __init__(self, in_dim, hidden_dims, dropout, activation, use_bias):
        super().__init__()
        dims = [in_dim] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [
                GraphConvolution(dims[i], dims[i + 1], dropout, activation, use_bias)
                for i in range(len(dims) - 1)
            ]
        )

    def forward(self, x, adj):
        h = x
        for layer in self.layers:
            h, _ = layer((h, adj))
        return h


class HGCNBlock(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dims,
        dropout,
        activation,
        use_bias,
        manifold_name,
        c,
        use_att,
        local_agg,
    ):
        super().__init__()
        dims = [in_dim] + list(hidden_dims)
        self.manifold = getattr(manifolds, manifold_name)()

        self.curvatures = []
        for i in range(len(dims)):
            buf_name = f"c_{i}"
            self.register_buffer(buf_name, torch.tensor([c], dtype=torch.float32))
            self.curvatures.append(getattr(self, buf_name))

        self.layers = nn.ModuleList(
            [
                hyp_layers.HyperbolicGraphConvolution(
                    self.manifold,
                    dims[i],
                    dims[i + 1],
                    self.curvatures[i],
                    self.curvatures[i + 1],
                    dropout,
                    activation,
                    use_bias,
                    use_att,
                    local_agg,
                )
                for i in range(len(dims) - 1)
            ]
        )

    def forward(self, x, adj):
        c0 = self.curvatures[0]
        x_tan = self.manifold.proj_tan0(x, c0)
        x_hyp = self.manifold.expmap0(x_tan, c0)
        h = self.manifold.proj(x_hyp, c0)

        for layer in self.layers:
            h, _ = layer((h, adj))

        c_last = self.curvatures[-1]
        h = self.manifold.logmap0(h, c_last)
        return h


class VAESPGCN(nn.Module):
    """VAE encoder -> (H)GCN -> VAE decoder.

    Note: Input shapes (x/sp/sp_mask/adj) are treated as fixed constants for now.
    Replace defaults once the Xenium data loader is finalized.
    """
    def __init__(
        self,
        n_gene,
        sp,
        sp_mask,
        n_batch: Optional[Iterable[int]] = None,
        z_dim: int = Z_DIM,
        encoder_layers: Optional[Iterable[int]] = None,
        decoder_layers: Optional[Iterable[int]] = None,
        activation=F.elu,
        observation_dist: str = "nb",
        batch_invariant: bool = False,
        graph_type: str = "GCN",
        graph_hidden_dims: Optional[Iterable[int]] = None,
        graph_dropout: float = 0.0,
        graph_use_bias: bool = True,
        manifold_name: str = "PoincareBall",
        manifold_c: float = 1.0,
        use_att: bool = False,
        local_agg: bool = False,
        n_sp_genes: int = DEFAULT_N_SP_GENES,
        dist_threshold: float = DEFAULT_DIST_THRESHOLD,
        sp_gene_threshold: float = DEFAULT_SP_GENE_THRESHOLD,
        dist_neg_weight: float = DEFAULT_DIST_NEG_WEIGHT,
        sp_gene_weight_mask: Optional[Iterable[int]] = None,
        use_z_mean: bool = True,
    ):
        super().__init__()
        if encoder_layers is None:
            encoder_layers = [128, 64, 32]
        if decoder_layers is None:
            decoder_layers = [32, 128]
        if graph_hidden_dims is None:
            graph_hidden_dims = [z_dim]
        if n_batch is None:
            n_batch = [0]

        self.n_gene = n_gene
        self.n_batch = list(n_batch)
        self.z_dim = z_dim
        self.observation_dist = observation_dist
        self.batch_invariant = batch_invariant
        self.use_z_mean = use_z_mean

        self.encoder = VAEEncoder(
            n_gene,
            self.n_batch,
            z_dim,
            encoder_layers,
            activation,
            batch_invariant,
            observation_dist,
            "normal",
        )

        if graph_type.upper() == "HGCN":
            self.graph = HGCNBlock(
                z_dim,
                graph_hidden_dims,
                graph_dropout,
                activation,
                graph_use_bias,
                manifold_name,
                manifold_c,
                use_att,
                local_agg,
            )
        else:
            self.graph = GCNBlock(
                z_dim,
                graph_hidden_dims,
                graph_dropout,
                activation,
                graph_use_bias,
            )
        graph_out_dim = graph_hidden_dims[-1]

        self.decoder = VAEDecoder(
            n_gene,
            self.n_batch,
            graph_out_dim,
            decoder_layers,
            activation,
            batch_invariant,
            observation_dist,
        )

        sp_tensor = torch.as_tensor(sp, dtype=torch.float32)
        sp_mask_tensor = torch.as_tensor(sp_mask, dtype=torch.float32)
        self.register_buffer("sp", sp_tensor)
        self.register_buffer("sp_mask", sp_mask_tensor)

        self.n_sp_genes = n_sp_genes
        self.dist_threshold = dist_threshold
        self.sp_gene_threshold = sp_gene_threshold
        self.dist_neg_weight = dist_neg_weight

        if sp_gene_weight_mask is None:
            weight = torch.zeros(n_sp_genes)
            weight[:6] = 1.0
            if n_sp_genes > 9:
                weight[9] = 1.0
        else:
            weight = torch.as_tensor(sp_gene_weight_mask, dtype=torch.float32)
        self.register_buffer("sp_gene_weight_mask", weight)

    def _batch_one_hot(self, batch_id, device):
        if self.batch_invariant or sum(self.n_batch) == 0:
            return None
        if len(self.n_batch) > 1:
            if batch_id is None or batch_id.dim() != 2:
                raise ValueError("batch_id must be 2D for multi-batch inputs.")
            one_hot = []
            for i, depth in enumerate(self.n_batch):
                one_hot.append(F.one_hot(batch_id[:, i], depth).float())
            return torch.cat(one_hot, dim=1).to(device)
        if batch_id is None:
            raise ValueError("batch_id must be provided for single-batch input.")
        return F.one_hot(batch_id, self.n_batch[0]).float().to(device)

    def _reparameterize(self, mu, var):
        std = torch.sqrt(var + EPS)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _kl_normal(self, mu, var):
        logvar = torch.log(var + EPS)
        kl = 0.5 * torch.sum(mu.pow(2) + var - logvar - 1.0, dim=1)
        return kl.mean()

    def _spatial_loss(self, z_mu, x):
        if self.sp is None or self.sp_mask is None:
            return torch.tensor(0.0, device=x.device)

        sp_gene = x[:, : self.n_sp_genes]
        sp_gene = F.relu(sp_gene - self.sp_gene_threshold)
        sp_gene = torch.log1p(sp_gene) / math.log(10.0)

        sp = self.sp.to(x.device)
        sp_mask = self.sp_mask.to(x.device)

        p1 = (z_mu.pow(2).sum(dim=1, keepdim=True)).expand(-1, sp.shape[0])
        p2 = (sp.pow(2).sum(dim=1)).unsqueeze(0).expand(z_mu.shape[0], -1)
        grid_dist = torch.sqrt(torch.clamp(p1 + p2 - 2.0 * z_mu @ sp.t(), min=EPS))

        cell_sp_mask_marginal = sp_mask.t().unsqueeze(0).transpose(1, 2)
        cell_sp_mask_marginal = cell_sp_mask_marginal * grid_dist.unsqueeze(2)

        sp_mask_neg = self.dist_neg_weight * (1.0 - sp_mask)
        cell_sp_mask_marginal = cell_sp_mask_marginal + sp_mask_neg.unsqueeze(0)

        tmp = F.relu(cell_sp_mask_marginal.min(dim=1).values - self.dist_threshold)
        tmp = tmp * sp_gene
        dist_loss = tmp.sum(dim=1).mean()

        denom = sp_mask.sum(dim=0, keepdim=True) + EPS
        sp_mask_weight = sp_mask / denom
        sp_mask_weight = sp_mask_weight * self.sp_gene_weight_mask

        cell_sp_mask = (sp_gene.unsqueeze(2) * sp_mask_weight.t().unsqueeze(0)).transpose(1, 2)
        cell_dist_mask = F.relu(grid_dist - self.dist_threshold).unsqueeze(2) * cell_sp_mask
        dist_loss = dist_loss + cell_dist_mask.sum()

        return dist_loss

    def forward(self, x, adj, batch_id=None):
        device = x.device
        batch_one_hot = self._batch_one_hot(batch_id, device)
        library_size = x.sum(dim=1, keepdim=True)

        z_mu, z_var = self.encoder(x, batch_one_hot)
        z = self._reparameterize(z_mu, z_var)
        gcn_in = z_mu if self.use_z_mean else z
        z_gcn = self.graph(gcn_in, adj)

        mu, sigma = self.decoder(z_gcn, batch_one_hot, library_size)
        if self.observation_dist == "nb":
            log_likelihood = log_likelihood_nb(x, mu, sigma)
        else:
            raise NotImplementedError("Only NB observation is implemented in PyTorch bridge.")

        log_likelihood = log_likelihood.mean()
        kl = self._kl_normal(z_mu, z_var)
        elbo = log_likelihood - kl

        dist_loss = self._spatial_loss(z_mu, x)
        loss = -elbo + dist_loss

        return {
            "loss": loss,
            "elbo": elbo,
            "log_likelihood": log_likelihood,
            "kl": kl,
            "dist_loss": dist_loss,
            "z_mu": z_mu,
            "z_gcn": z_gcn,
            "mu": mu,
            "sigma": sigma,
        }
