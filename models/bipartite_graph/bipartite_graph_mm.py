from typing import Optional

import torch
import torch.nn as nn

from models.bipartite_graph.bipartite_graph_layers import SparseBipartiteGraphLayer


class BipartiteGraph(nn.Module):
    """
    Fuse scalar tabular values, metadata, and image patch embeddings.
    """

    def __init__(
        self,
        tab_channels: int,
        img_channels: int,
        meta_channels: int,
        in_dim: int,
        hidden_dim: Optional[int] = None,
        n_layers: int = 4,
        attn_head: int = 4,
        init_query_fn: str = "zeros",
        dropout: float = 0.0,
        edge_dropout: float = 0.0,
        indicator_mode: str = "mlp",
    ):
        super().__init__()
        if indicator_mode != "mlp":
            raise ValueError("BGE_DPM_enc only supports indicator_mode='mlp'.")

        self.tab_channels = tab_channels
        self.img_channels = img_channels
        self.meta_channels = meta_channels
        self.all_channels = tab_channels + img_channels + meta_channels
        self.in_dim = in_dim
        self.hidden_dim = in_dim if hidden_dim is None else hidden_dim

        self.module = SparseBipartiteGraphLayer(
            num_channels=self.all_channels,
            in_dim=in_dim,
            nkernel=self.hidden_dim,
            n_layers=n_layers,
            attn_head=attn_head,
            dropout=dropout,
            edge_dropout=edge_dropout,
        )

        self.act = nn.GELU()
        self.edge_scalar_proj = nn.Sequential(
            nn.Linear(1, self.in_dim),
            nn.LayerNorm(self.in_dim),
            self.act,
            nn.Dropout(dropout),
            nn.Linear(self.in_dim, self.in_dim),
        )

        self.init_query_fn = init_query_fn
        self._init_query_value()

    def _init_query_value(self):
        if self.init_query_fn == "zeros":
            self.init_query_value = torch.zeros((1, 1, 1, self.in_dim))
        elif self.init_query_fn == "learnable":
            self.init_query_value = nn.Parameter(torch.zeros((1, 1, 1, self.in_dim)))
        else:
            raise ValueError("BGE_DPM_enc only supports graph_init_query_fn='zeros' or 'learnable'.")

    def forward(
        self,
        obs_time: torch.Tensor,
        query_time: torch.Tensor,
        x_tab: torch.Tensor,
        x_meta: torch.Tensor,
        x_img: torch.Tensor,
        tab_mask: torch.Tensor,
        img_mask: Optional[torch.Tensor] = None,
        meta_mask: Optional[torch.Tensor] = None,
        return_all: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, num_obs, num_tab = x_tab.shape
        _, _, num_img, dim = x_img.shape
        _, _, num_meta = x_meta.shape
        _, num_query = query_time.shape

        device = x_img.device
        dtype = x_img.dtype

        if num_tab != self.tab_channels or num_img != self.img_channels or num_meta != self.meta_channels:
            raise ValueError(
                f"x_tab({num_tab})/x_img({num_img})/x_meta({num_meta}) channel dims must match "
                f"tab_channels({self.tab_channels})/img_channels({self.img_channels})/meta_channels({self.meta_channels})."
            )
        if dim != self.in_dim:
            raise ValueError(f"x_img({dim}) last dim must match in_dim({self.in_dim}).")

        tab_obs = tab_mask.bool()
        if meta_mask is None:
            meta_obs = torch.ones(bsz, 1, num_meta, device=device, dtype=torch.bool)
        else:
            meta_obs = meta_mask.bool()

        if img_mask is None:
            img_obs = torch.ones(bsz, num_obs, num_img, device=device, dtype=torch.bool)
        else:
            img_obs = img_mask.bool()

        obs_mask_obs = torch.cat([tab_obs, meta_obs.expand(bsz, num_obs, num_meta), img_obs], dim=-1)

        obs_mask_query = torch.zeros(bsz, num_query, self.all_channels, device=device, dtype=torch.bool)
        obs_mask_query[:, :, num_tab:num_tab + num_meta] = meta_obs.expand(bsz, num_query, num_meta)

        obs_mask_all = torch.cat([obs_mask_obs, obs_mask_query], dim=1)

        target_mask_obs = torch.zeros(bsz, num_obs, self.all_channels, device=device, dtype=torch.bool)
        target_mask_query = ~obs_mask_query
        target_mask_all = torch.cat([target_mask_obs, target_mask_query], dim=1)

        if (obs_mask_all & target_mask_all).any():
            raise ValueError("obs_mask_all and target_mask_all overlap.")

        x_tab_emb = self.edge_scalar_proj(x_tab.unsqueeze(dim=-1))
        x_meta_emb = self.edge_scalar_proj(x_meta.unsqueeze(dim=-1))
        obs_edge_values = torch.cat([x_tab_emb, x_meta_emb.expand(-1, num_obs, -1, -1), x_img], dim=2)
        obs_edge_values = obs_edge_values * obs_mask_obs[..., None].to(dtype)

        init_q = self.init_query_value.to(device=device, dtype=dtype)
        tab_q = init_q.expand(bsz, num_query, num_tab, dim)
        meta_q = x_meta_emb.expand(bsz, num_query, -1, -1)
        img_q = init_q.expand(bsz, num_query, num_img, dim)
        query_edge_values = torch.cat([tab_q, meta_q, img_q], dim=2)

        edge_values = torch.cat([obs_edge_values, query_edge_values], dim=1)
        time_points = torch.cat([obs_time, query_time], dim=1)

        out = self.module(
            time_points=time_points,
            embeddings=edge_values,
            obs_mask=obs_mask_all,
            target_mask=target_mask_all,
            return_all=return_all,
        )

        if not return_all:
            out = out[:, -num_query:, :, :]

        tab_slice = slice(0, num_tab)
        img_slice = slice(num_tab + num_meta, num_tab + num_meta + num_img)

        return out[:, :, tab_slice, :], out[:, :, img_slice, :]
