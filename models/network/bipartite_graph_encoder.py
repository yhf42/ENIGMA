import argparse
import torch
import torch.nn as nn
from typing import Optional
from models.encoder.img_encoder import create_img_encoder
from models.bipartite_graph.bipartite_graph_mm import BipartiteGraph

in_tokens_dict = {
    "cls_token": 1,
    "patch_token": 512,
    "all_token": 513,
}


class BipartiteGraphEncoder(nn.Module):
    """
    End-to-end encoder that turns longitudinal image volumes into query-time graph embeddings.
    Pipeline:
      1) Encode each 3D image with the configured ViT backbone to get patch/CLS tokens.
      2) Keep CLS/patch/all tokens per `args.input_fn` as graph image tokens.
      3) Project tokens to `graph_in_dim` and fuse them with tabular + meta channels through a bipartite graph.

    The forward pass returns a dict with tabular/image embeddings at query timestamps, or all timestamps when
    `return_all=True`.
    """

    def __init__(self, args) -> None:
        super().__init__()
        self.args = args

        self.num_metadata = args.num_metadata
        self.num_tabTS = args.num_tabTS

        self.graph_cl_token = getattr(args, "graph_cl_token", False)
        if self.graph_cl_token:
            # use img cls token (place-holder + vit cls token ) for CLIP contrastive learning
            self.input_fn = "all_token"
            print("[BipartiteGraphEncoder] Using graph CLS token with all image tokens.")
        else:
            # when we don't use cls token to CLIP, we use avg pooling
            self.input_fn = getattr(args, "input_fn", "patch_token")

        # imaging backbone + projection
        self.encoder_imaging, self.image_dim = self.create_imaging_model(args)

        # token selection config
        self.in_tokens = in_tokens_dict[self.input_fn]
        self.num_tokens = self.in_tokens

        # bipartite graph
        graph_in_dim = getattr(args, "graph_in_dim", self.image_dim)
        graph_latent_dim = getattr(args, "graph_latent_dim", 256)
        self.graph_latent_dim = graph_latent_dim

        # image token projector
        self.image_proj = (
            nn.Linear(self.image_dim, graph_in_dim)
            if self.image_dim != graph_in_dim
            else nn.Identity()
        )
        self.bipartite_graph = BipartiteGraph(
            tab_channels=self.num_tabTS,
            img_channels=self.num_tokens,
            meta_channels=self.num_metadata,
            in_dim=graph_in_dim,
            hidden_dim=graph_latent_dim,
            n_layers=getattr(args, "graph_layers", 4),
            attn_head=getattr(args, "graph_num_heads", 4),
            init_query_fn=getattr(args, "graph_init_query_fn", "learnable"),
            dropout=getattr(args, "graph_embd_dropout", 0.0),
            edge_dropout=getattr(args, "graph_edge_dropout", 0.3),
        )

    def create_imaging_model(self, args):
        encoder_imaging, pooled_dim = create_img_encoder(args)
        return encoder_imaging, pooled_dim

    def _select_img_tokens(self, img_tokens: torch.Tensor) -> torch.Tensor:
        """Pick CLS/patch/all tokens based on self.input_fn."""
        if self.input_fn == "cls_token":
            img_tokens = img_tokens[:, :1, :]
        elif self.input_fn == "patch_token":
            img_tokens = img_tokens[:, 1:, :]
        elif self.input_fn == "all_token":
            pass
        else:
            raise ValueError(f"Unsupported input_fn: {self.input_fn}")
        return img_tokens
    def _select_output_cls_tokens(self, img_tokens: torch.Tensor) -> torch.Tensor:
        """Pick CLS tokens after bipartite graph fusion from output edge encodings."""
        return img_tokens[:, :, 0, :], img_tokens[:, :, 1:, :]
    def forward(
        self,
        x_img: torch.Tensor,  # (B, N, 1, D, H, W)
        x_tab: torch.Tensor,  # (B, N, C1)
        x_meta: torch.Tensor,  # (B, 1, C2) broadcastable to obs/query times
        obs_time: torch.Tensor,  # (B, N)
        query_time: torch.Tensor,  # (B, K)
        tab_mask: torch.Tensor,  # (B, N, C1) tabular assume always missing, we need it explicitly
        img_mask: Optional[torch.Tensor] = None,  # (B, N, N_p) img assume not always missing
        meta_mask: Optional[torch.Tensor] = None,  # (B, 1, C2) metadata assume not always missing
        return_all: bool = True,
        use_encoder_cls_token: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Encode images and fuse with tabular/meta data via a bipartite graph.

        Args:
            x_img: Observed image volumes shaped (B, N, C_img, D, H, W).
            x_tab: Tabular scalars for observed times, shape (B, N, C1).
            x_meta: Metadata constant across time or broadcastable, shape (B, 1, C2).
            obs_time: Observation timestamps, shape (B, N).
            query_time: Query timestamps, shape (B, K).
            tab_mask: Boolean mask marking available tabular values, shape (B, N, C1).
            img_mask: Optional boolean mask for available image tokens, shape (B, N, N_p).
            meta_mask: Optional boolean mask for available meta values, shape (B, 1, C2).
            return_all: When True, return embeddings for obs+query times; otherwise only query times.

        Returns:
            {"tab_embd": (B, K, C1, dm) or (B, N+K, C1, dm),
             "img_embd": (B, K, N_p, dm) or (B, N+K, N_p, dm)}.
        """
        B, N = x_img.shape[:2]
        _, K = query_time.shape

        # encode images -> tokens
        x_img = x_img.reshape(B * N, *x_img.shape[2:])
        x_img = self.encoder_imaging(x_img)  # (B*T, 1+N, d_img)
        x_img = self._select_img_tokens(x_img)
        x_img = self.image_proj(x_img)
        x_img = x_img.reshape(B, N, self.num_tokens, -1)

        # bipartite graph fusion
        x_tab_embd, x_img_embd = self.bipartite_graph(
            obs_time=obs_time,
            query_time=query_time,
            x_tab=x_tab,
            x_meta=x_meta,
            x_img=x_img,
            tab_mask=tab_mask,
            img_mask=img_mask,
            meta_mask=meta_mask,
            return_all=return_all,
        )
        #  for use_encoder_cls_token=True, we pass the cls token of mmencoder as the first token of img_embd
        if use_encoder_cls_token:
            cls_token, _ = self._select_output_cls_tokens(x_img_embd)
        else:
            cls_token, x_img_embd = self._select_output_cls_tokens(x_img_embd)
        return {
            "tab_embd": x_tab_embd,  # (B,T, C1, dm)
            "img_embd": x_img_embd,  # (B,T, N_p, dm) / (B,T, N_p+1, dm) for use_encoder_cls_token=True
            "tab_embd_query": x_tab_embd[:, -K:],  # (B,K, C1, dm)
            "img_embd_query": x_img_embd[:, -K:], # (B,K, C1, dm) / (B,T, N_p+1, dm) for use_encoder_cls_token=True
            "cls_token": cls_token,  # (B,T,dm)
        }

MMBiGraphTSEncoderCLIP = BipartiteGraphEncoder


if __name__ == "__main__":
    hparams = argparse.Namespace(
        # image encoder
        model="vit-b_3d",
        in_channels=1,
        input_size=128,
        imaging_pretrained=False,
        imaging_pretrained_name=None,
        imaging_pretrained_path=None,
        # data dims
        num_metadata=5,
        num_tabTS=22,
        input_fn="patch_token", 
        # graph
        graph_in_dim=768,
        graph_latent_dim=512,
        graph_num_heads=4,
        graph_layers=4,

        graph_init_query_fn="zeros", 
        graph_embd_dropout=0.0,
        graph_edge_dropout=0.0,
        graph_cl_token=True
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MMBiGraphTSEncoderCLIP(hparams).to(device)

    # toy data
    B, T_obs, K = 8, 3, 1
    x_i = torch.randn(B, T_obs, 1, hparams.input_size, hparams.input_size, hparams.input_size, device=device)
    x_tab = torch.randn(B, T_obs, hparams.num_tabTS, device=device)
    x_meta = torch.randn(B, 1, hparams.num_metadata, device=device)
    obs_time = torch.linspace(0, 1, steps=T_obs, device=device).unsqueeze(0).repeat(B, 1)
    query_time = torch.full((B, K), 1.5, device=device)
    tab_mask = torch.ones_like(x_tab, dtype=torch.bool)

    out = model(
        x_img=x_i,
        x_tab=x_tab,
        x_meta=x_meta,
        obs_time=obs_time,
        query_time=query_time,
        tab_mask=tab_mask,
        img_mask=None,
        meta_mask=None,
        return_all=True,
    )
