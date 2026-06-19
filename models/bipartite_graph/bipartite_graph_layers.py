from typing import Optional

import torch
import torch.nn as nn

from .attention import BipartiteMaskedAttention


def batch_flatten(x_list, mask):
    bsz, seq_len, channels = x_list[0].shape
    mask_flat = mask.view(bsz, seq_len * channels)
    observed_counts = mask_flat.sum(dim=1)
    max_count = observed_counts.max().to(torch.int64).item()

    indices = torch.arange(max_count, device=mask.device).expand(bsz, max_count)
    mask_indices = indices < observed_counts.unsqueeze(1)

    y_padded = []
    for x in x_list:
        x_flat = x.reshape(bsz, seq_len * channels)
        observed_values = x_flat[mask_flat.bool()]
        padded = torch.full((bsz, max_count), 0, device=mask.device, dtype=x_flat.dtype)
        padded[mask_indices] = observed_values
        y_padded.append(padded)

    return y_padded


def batch_flatten_feature(x_list, mask):
    bsz, seq_len, channels, dim = x_list[0].shape
    mask_flat = mask.view(bsz, seq_len * channels)
    observed_counts = mask_flat.sum(dim=1)
    max_count = observed_counts.max().to(torch.int64).item()

    indices = torch.arange(max_count, device=mask.device).expand(bsz, max_count)
    mask_indices = indices < observed_counts.unsqueeze(1)

    y_padded = []
    for x in x_list:
        x_flat = x.reshape(bsz, seq_len * channels, dim)
        observed_values = x_flat[mask_flat.bool()]
        padded = x.new_zeros((bsz, max_count, dim))
        padded[mask_indices] = observed_values
        y_padded.append(padded)
    return y_padded


def gather(x, inds):
    return x.gather(1, inds[:, :, None].repeat(1, 1, x.shape[-1]))


class EdgeInit(nn.Module):
    def __init__(self, in_dim: int, nkernel: int, dropout: float, act: nn.Module):
        super().__init__()
        self.in_dim = in_dim
        self.act = act
        self.norm = nn.LayerNorm(2 * in_dim)
        self.proj = nn.Sequential(
            nn.Linear(2 * in_dim, in_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(in_dim, nkernel),
        )
        self.skip_emb = nn.Linear(in_dim, nkernel)
        self.skip_indicator = nn.Linear(in_dim, nkernel)

    def forward(self, u_raw: torch.Tensor) -> torch.Tensor:
        emb_part, ind_part = torch.split(u_raw, self.in_dim, dim=-1)
        fused = self.norm(u_raw)
        main = self.proj(fused)
        skip = self.skip_emb(emb_part) + self.skip_indicator(ind_part)
        return self.act(main + skip)


class SparseBipartiteGraphLayer(nn.Module):
    def __init__(
        self,
        num_channels: int,
        in_dim: int,
        nkernel: Optional[int] = None,
        n_layers: int = 3,
        attn_head: int = 4,
        dropout: float = 0.0,
        edge_dropout: float = 0.0,
    ):
        super().__init__()
        self.nkernel = nkernel if nkernel is not None else in_dim
        self.edge_dim = in_dim
        self.nheads = attn_head
        self.n_layers = n_layers
        self.act = nn.GELU()

        self.time_init = nn.Linear(1, self.nkernel)
        self.ind_init = nn.Linear(1, in_dim)
        self.edge_init = EdgeInit(
            in_dim=in_dim,
            nkernel=self.nkernel,
            dropout=dropout,
            act=self.act,
        )

        self.channel_time_attn = nn.ModuleList(
            [
                BipartiteMaskedAttention(
                    self.nkernel,
                    2 * self.nkernel,
                    2 * self.nkernel,
                    self.nkernel,
                    attn_head,
                    ln=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.time_channel_attn = nn.ModuleList(
            [
                BipartiteMaskedAttention(
                    self.nkernel,
                    2 * self.nkernel,
                    2 * self.nkernel,
                    self.nkernel,
                    attn_head,
                    ln=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.edge_nn = nn.ModuleList(
            [nn.Linear(3 * self.nkernel, self.nkernel) for _ in range(n_layers)]
        )

        self.out = nn.Sequential(
            nn.Linear(3 * self.nkernel, 1024),
            self.act,
            nn.Dropout(dropout),
            nn.Linear(1024, in_dim),
        )
        self.channel_emb = nn.Sequential(
            nn.Embedding(num_channels, self.nkernel),
            nn.LayerNorm(self.nkernel),
        )
        self.edge_dropout = edge_dropout

    def _build_indices(
        self,
        time_steps: torch.Tensor,
        num_channels: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = time_steps.shape[0], time_steps.shape[1]
        t_inds = torch.arange(seq_len, device=device).expand(bsz, num_channels, -1).permute(0, 2, 1)
        c_inds = torch.arange(num_channels, device=device).expand(bsz, seq_len, -1)
        return t_inds, c_inds

    def _create_masks(
        self,
        mk: torch.Tensor,
        t_inds_flat: torch.Tensor,
        c_inds_flat: torch.Tensor,
        time: torch.Tensor,
        num_channels: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = time.shape[0], time.shape[1]
        max_count = mk.shape[1]

        t_mask = torch.zeros((bsz, seq_len, max_count), device=device, dtype=mk.dtype)
        c_mask = torch.zeros((bsz, num_channels, max_count), device=device, dtype=mk.dtype)

        t_mask.scatter_(dim=1, index=t_inds_flat[:, None, :], src=mk[:, None, :])
        c_mask.scatter_(dim=1, index=c_inds_flat[:, None, :], src=mk[:, None, :])

        return t_mask, c_mask

    def _encode_features(
        self,
        u_raw: torch.Tensor,
        time: torch.Tensor,
        channel_emb: torch.Tensor,
        mask_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_encoded = self.edge_init(u_raw) * mask_f[:, :, None]
        time_encoded = torch.sin(self.time_init(time))
        channel_encoded = self.act(channel_emb)
        return edge_encoded, time_encoded, channel_encoded

    def _drop_edge(self, mk: torch.Tensor, mask_f: torch.Tensor, tgt_mask_f: torch.Tensor) -> torch.Tensor:
        droppable_f = mask_f.bool() & (~tgt_mask_f.bool())
        keep_f = (torch.rand_like(mk) > self.edge_dropout)
        keep_f = keep_f * droppable_f.to(keep_f.dtype) + (~droppable_f).to(keep_f.dtype)
        return mk * keep_f

    def reconstruct_y(self, y_mask: torch.Tensor, y_flat: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels = y_mask.shape
        dim = y_flat.shape[-1]
        out = torch.zeros((bsz, seq_len, channels, dim), device=y_flat.device, dtype=y_flat.dtype)

        true_indices = torch.nonzero(y_mask, as_tuple=True)
        out[true_indices] = y_flat[mask_f.bool()]
        return out

    def forward(
        self,
        time_points: torch.Tensor,
        embeddings: torch.Tensor,
        obs_mask: torch.Tensor,
        target_mask: torch.Tensor,
        return_all: bool = False,
    ) -> torch.Tensor:
        bsz, _, channels, _ = embeddings.shape

        obs_b = obs_mask.bool() if obs_mask.dtype != torch.bool else obs_mask
        tgt_b = target_mask.bool() if target_mask.dtype != torch.bool else target_mask
        exist_b = obs_b | tgt_b

        time = time_points.unsqueeze(-1)
        t_inds, c_inds = self._build_indices(time_points, channels, time.device)
        channel_ids = torch.arange(channels, device=time.device)
        channel_emb = self.channel_emb(channel_ids)[None, :, :].expand(bsz, -1, -1)

        t_inds_f, tgt_mask_f, c_inds_f, mask_f = batch_flatten(
            [t_inds, tgt_b.float(), c_inds, exist_b],
            exist_b,
        )
        (emb_f,) = batch_flatten_feature([embeddings], exist_b)

        target_indicator = tgt_mask_f.float()
        edge_input = torch.cat([emb_f, self.ind_init(target_indicator[:, :, None])], dim=-1)

        mk = mask_f.to(dtype=embeddings.dtype)
        if self.training and self.edge_dropout > 0.0:
            mk = self._drop_edge(mk, mask_f, tgt_mask_f)

        t_mask, c_mask = self._create_masks(mk, t_inds_f.long(), c_inds_f.long(), time, channels, time.device)

        edge_emb, time_emb, channel_emb = self._encode_features(edge_input, time, channel_emb, mk)

        for idx in range(self.n_layers):
            t_gathered = gather(time_emb, t_inds_f.long())
            c_gathered = gather(channel_emb, c_inds_f.long())

            channel_emb = self.channel_time_attn[idx](
                channel_emb,
                torch.cat([t_gathered, edge_emb], -1),
                c_mask,
            )
            time_emb = self.time_channel_attn[idx](
                time_emb,
                torch.cat([c_gathered, edge_emb], -1),
                t_mask,
            )

            edge_update = torch.cat([edge_emb, t_gathered, c_gathered], dim=-1)
            edge_emb = self.act(edge_emb + self.edge_nn[idx](edge_update)) * mk[:, :, None]

        t_gathered = gather(time_emb, t_inds_f.long())
        c_gathered = gather(channel_emb, c_inds_f.long())
        out_f = self.out(torch.cat([edge_emb, t_gathered, c_gathered], dim=-1))

        if return_all:
            return self.reconstruct_y(exist_b, out_f, mask_f.bool())
        return self.reconstruct_y(tgt_b, out_f, tgt_mask_f.bool())
