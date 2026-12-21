"""
Several models of one architecture as one, for play: a batch of n = G * m rows runs its first m
rows through the first model, the next m through the second and so on, each in one batched
matmul per layer instead of a launch per model and layer. Small batches of many models (a league:
learners and frozen opponents of every character) then cost about what one model's batch of all
their rows does.

`group(models)` builds it: a copy of the first model's structure in which every Linear, LayerNorm
and Embedding holds the stacked parameters of all G models. It is a Model, so StreamingPolicy and
the rest of play take it as it is (with n rows, n a multiple of G). `refresh` copies the models'
current parameters in, after an update.
"""

import copy
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from fax.model import Model, _CausalSelfAttentionRoPE


def _groups(x: torch.Tensor, G: int) -> torch.Tensor:
    """x (n, ...) as (G, n / G, ...)."""
    assert x.shape[0] % G == 0, f'{x.shape[0]} rows do not split into {G} models'
    return x.view(G, x.shape[0] // G, *x.shape[1:])


class GroupedLinear(nn.Module):
    def __init__(self, layers: Sequence[nn.Linear]) -> None:
        super().__init__()
        self.G = len(layers)
        weights = torch.stack([layer.weight.detach() for layer in layers])  # (G, out, in)
        self.weight = nn.Parameter(weights.transpose(1, 2).contiguous())  # (G, in, out)
        self.bias = (  # (G, 1, out)
            nn.Parameter(torch.stack([layer.bias.detach() for layer in layers])[:, None])
            if layers[0].bias is not None
            else None
        )

    def refresh(self, layers: Sequence[nn.Linear]) -> None:
        for g, layer in enumerate(layers):
            self.weight[g].copy_(layer.weight.T)
            if self.bias is not None:
                self.bias[g, 0].copy_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xg = _groups(x, self.G).reshape(self.G, -1, shape[-1])  # (G, rows, in)
        w = self.weight.to(xg.dtype) if not torch.is_autocast_enabled() else self.weight
        y = torch.bmm(xg, w) if self.bias is None else torch.baddbmm(self.bias, xg, w)
        return y.view(*shape[:-1], y.shape[-1])


class GroupedLayerNorm(nn.Module):
    def __init__(self, layers: Sequence[nn.LayerNorm]) -> None:
        super().__init__()
        self.G = len(layers)
        self.shape = layers[0].normalized_shape
        self.eps = layers[0].eps
        # (G, D) each
        self.weight = nn.Parameter(torch.stack([layer.weight.detach() for layer in layers]))
        self.bias = nn.Parameter(torch.stack([layer.bias.detach() for layer in layers]))

    def refresh(self, layers: Sequence[nn.LayerNorm]) -> None:
        for g, layer in enumerate(layers):
            self.weight[g].copy_(layer.weight)
            self.bias[g].copy_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _groups(F.layer_norm(x, self.shape, None, None, self.eps), self.G)
        extra = (1,) * (y.dim() - 3)  # (G, m, ..., D): the parameters broadcast over the middle
        w = self.weight.view(self.G, 1, *extra, -1)
        b = self.bias.view(self.G, 1, *extra, -1)
        return (y * w + b).view(x.shape)


class GroupedEmbedding(nn.Module):
    def __init__(self, layers: Sequence[nn.Embedding]) -> None:
        super().__init__()
        self.G = len(layers)
        self.num = layers[0].num_embeddings
        # (G * num, D): model g's table at rows g * num on
        self.weight = nn.Parameter(torch.cat([layer.weight.detach() for layer in layers]))

    def refresh(self, layers: Sequence[nn.Embedding]) -> None:
        for g, layer in enumerate(layers):
            self.weight[g * self.num : (g + 1) * self.num].copy_(layer.weight)

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        n = index.shape[0]
        group = torch.arange(n, device=index.device) // (n // self.G)
        offset = (group * self.num).view(n, *(1,) * (index.dim() - 1))
        return F.embedding(index + offset, self.weight)


_GROUPED = {
    nn.Linear: GroupedLinear,
    nn.LayerNorm: GroupedLayerNorm,
    nn.Embedding: GroupedEmbedding,
}


def _leaves(model: nn.Module) -> List[str]:
    return [name for name, m in model.named_modules() if type(m) in _GROUPED]


def group(models: Sequence[Model]) -> Model:
    """The models as one (see the module docstring): all must share the first one's architecture."""
    first = models[0]
    # relative position keeps a raw parameter (Er) that would not be grouped
    assert isinstance(first.transformer['h'][0].attn, _CausalSelfAttentionRoPE), 'RoPE models only'
    names = _leaves(first)
    for m in models[1:]:
        assert _leaves(m) == names, 'the models differ in architecture'
    grouped = copy.deepcopy(first)
    for name in names:
        parent_name, _, leaf = name.rpartition('.')
        parent = grouped.get_submodule(parent_name) if parent_name else grouped
        layers = [m.get_submodule(name) for m in models]
        setattr(parent, leaf, _GROUPED[type(layers[0])](layers))
    grouped.n_models = len(models)  # type: ignore[assignment]
    return grouped.eval()


@torch.no_grad()
def refresh(grouped: Model, models: Sequence[Model]) -> None:
    """Copy the models' current parameters into `grouped`, as group built it from them."""
    assert len(models) == grouped.n_models
    for name, module in grouped.named_modules():
        if hasattr(module, 'refresh') and isinstance(module, tuple(_GROUPED.values())):
            module.refresh([m.get_submodule(name) for m in models])
