import torch
from typing import Optional
from models.network.bipartite_graph_encoder import BipartiteGraphEncoder
from models.DPM.memory_attn import DPMNet


def _cfg_get(args, new_name: str, old_name: str, default):
    if hasattr(args, new_name):
        return getattr(args, new_name)
    return getattr(args, old_name, default)


class BGEDPMEncoder(BipartiteGraphEncoder):
    """
    BGE encoder with DPM memory selection.
    """

    def __init__(self, args) -> None:
        super().__init__(args)
        graph_in_dim = getattr(args, "graph_in_dim", self.image_dim)
        self.dpm_use_text_memory = bool(_cfg_get(args, "dpm_use_text_memory", "pmn_use_text_memory", True))

        self.dpm = DPMNet(
            d_proto=int(_cfg_get(args, "dpm_d_proto", "pmn_d_proto", 1024)),
            memory_len=int(_cfg_get(args, "dpm_memory_len", "pmn_memory_len", 8)),
            text_dim=int(_cfg_get(args, "dpm_text_dim", "pmn_text_dim", 768)),
            mm_dim=int(graph_in_dim),
            num_views=int(_cfg_get(args, "dpm_num_views", "pmn_num_views", 2)),
            noise_std=float(_cfg_get(args, "dpm_noise_std", "pmn_noise_std", 0.2)),
            feat_drop_rate=float(_cfg_get(args, "dpm_feat_drop_rate", "pmn_feat_drop_rate", 0.5)),
            tau_route=float(_cfg_get(args, "dpm_tau_route", "pmn_tau_route", 1.5)),
            conf_temperature=float(_cfg_get(args, "dpm_conf_temperature", "pmn_conf_temperature", 0.1)),
            entropy_thres=float(_cfg_get(args, "dpm_entropy_thres", "pmn_entropy_thres", 0.9)),
            use_time_encoding=bool(_cfg_get(args, "dpm_use_time_encoding", "pmn_use_time_encoding", True)),
            w_swav=float(_cfg_get(args, "dpm_w_swav", "pmn_w_swav", 1.0)),
            w_txt=float(_cfg_get(args, "dpm_w_txt", "pmn_w_txt", 1.0)),
            m_ratio=float(_cfg_get(args, "dpm_m_ratio", "pmn_m_ratio", 0.25)),
            tau_gate=float(_cfg_get(args, "dpm_tau_gate", "pmn_tau_gate", 1.5)),
            w_gate_budget=float(_cfg_get(args, "dpm_w_gate_budget", "pmn_w_gate_budget", getattr(args, "w_gate_budget", 1e-2))),
            w_gate_sharp=float(_cfg_get(args, "dpm_w_gate_sharp", "pmn_w_gate_sharp", getattr(args, "w_gate_sharp", 1e-2))),
            use_text_memory=self.dpm_use_text_memory,
        )


    def forward(
        self,
        x_img: torch.Tensor,
        x_tab: torch.Tensor,
        x_meta: torch.Tensor,
        obs_time: torch.Tensor,
        query_time: torch.Tensor,
        tab_mask: torch.Tensor,
        img_mask: Optional[torch.Tensor] = None,
        meta_mask: Optional[torch.Tensor] = None,
        return_all: bool = False,
        use_encoder_cls_token: bool = True,
        text_embd: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass: base encoder + DPM.

        Additional Args:
            text_embd: all-time text token embedding from CLIP text encoder.
                Supported shape:
                - (B, T, N_text, text_dim)
                When provided, DPM runs and outputs are included in the result dict.
        Additional Returns:
            "dpm_selected_summary_token": (B, 2*d_proto) or None
            "dpm_loss": scalar tensor or None
        """
        out = super().forward(
            x_img=x_img, x_tab=x_tab, x_meta=x_meta,
            obs_time=obs_time, query_time=query_time,
            tab_mask=tab_mask, img_mask=img_mask, meta_mask=meta_mask,
            return_all=return_all,
            use_encoder_cls_token=use_encoder_cls_token,
        )

        out["dpm_loss"] = None
        out["dpm_selected"] = None
        out["dpm_selected_summary_token"] = None
        out["dpm_mm_key"] = None
        out["dpm_router_assignment"] = None
        out["dpm_swav_assignment"] = None

        tab_embd = out["tab_embd"]
        img_embd = out["img_embd"]
        if self.graph_cl_token:
            img_embd = img_embd[:, :, 1:, :]
        mm_embd = torch.cat([tab_embd, img_embd], dim=2)  # (B, N1+N2, dm)
        all_time = torch.cat([obs_time, query_time], dim=1)


        if self.dpm_use_text_memory and text_embd is not None:
            dpm_out = self.dpm((mm_embd, all_time, text_embd))
        else:
            dpm_out = self.dpm((mm_embd, all_time))
        out["dpm_loss"] = dpm_out["dpm_loss"]
        out["dpm_swav_assignment"] = dpm_out["swav_assignment"]
        out["dpm_router_assignment"] = dpm_out["router_assignment"]
        out["dpm_selected"] = dpm_out.get("selected")
        out["dpm_selected_summary_token"] = dpm_out.get("selected_summary_token")
        out["dpm_mm_key"] = dpm_out.get("mm_key")

        return out

    @property
    def pmn(self):
        return self.dpm
