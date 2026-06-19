import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple
import math

@torch.no_grad()
def sinkhorn_knopp(out):
    """
    Non-distributed version of Sinkhorn-Knopp algorithm
    """
    # parameters for SK
    epsilon = 0.03  # for numerical stability of Sinkhorn-Knopp
    sinkhorn_iterations = 3  # iters for Sinkhorn-Knopp

    # compute the Q matrix
    out = out - out.max(dim=1, keepdim=True).values
    Q = torch.exp(out / epsilon).t()  # Q: K×B
    B = Q.shape[1]  # num of samples (batch size)
    K = Q.shape[0]  # memory length (a.k.a prototype length)

    # Normalize the matrix so that the sum equals 1
    Q /= torch.sum(Q)

    # Sinkhorn-Knopp iteration
    for _ in range(sinkhorn_iterations):
        # Normalize each row: the total weight of each prototype must be 1/K
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= K

        # Normalize each column: the total weight of each sample must be 1/B
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B

    Q *= B  #  Column sums must equal 1 to ensure Q is an assignment matrix
    return Q.t()


class QKVAttention(nn.Module):
    def __init__(self, d_model, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.W_q = nn.Linear(d_model, d_model)
        self.W_kv = nn.Linear(2 * d_model, 2 * d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        # Support both [B, D] and [B, N, D] inputs.
        squeeze_q = False
        if q.dim() == 2:
            q = q.unsqueeze(1)
            squeeze_q = True
        if k.dim() == 2:
            k = k.unsqueeze(1)
        if v.dim() == 2:
            v = v.unsqueeze(1)

        if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
            raise ValueError(
                f"QKVAttention expects 2D/3D tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        if q.size(0) != k.size(0) or q.size(0) != v.size(0):
            raise ValueError(
                f"Batch size mismatch in attention: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )

        q = self.W_q(q)  # [B, Lq, D]
        kv = torch.cat((k, v), dim=-1)
        kv = self.W_kv(kv)  # [B, Lk, 2D]
        k, v = kv.chunk(2, dim=-1)  # [B, Lk, D], [B, Lk, D]

        attn_mask = None
        if mask is not None:
            if mask.dim() == 2:
                # [B, Lk] -> [B, 1, Lk]
                attn_mask = mask[:, None, :].to(torch.bool)
            elif mask.dim() == 3:
                # [B, Lq, Lk]
                attn_mask = mask.to(torch.bool)
            else:
                raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False
        )  # [B, Lq, D]

        out = self.W_o(out)
        if squeeze_q:
            out = out.squeeze(1)
        return out

class LearnableSinTimeEncoding(nn.Module):
    """
    Learnable sinusoidal time encoding.
    time: (B,T) -> (B,T,D)
    """
    def __init__(self, d_model: int, scale: float = 1.0, learn_phase: bool = True):
        super().__init__()
        self.d_model = d_model
        half = d_model // 2
        self.freq = nn.Parameter(torch.randn(half) * scale)
        self.phase = nn.Parameter(torch.zeros(half)) if learn_phase else None
        self.extra = nn.Linear(1, 1, bias=False) if (d_model % 2 == 1) else None

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        t = time.unsqueeze(-1).float()          # (B,T,1)
        w = self.freq.view(1, 1, -1)            # (1,1,half)
        angles = t * w
        if self.phase is not None:
            angles = angles + self.phase.view(1, 1, -1)

        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B,T,2*half)
        if self.extra is not None:
            emb = torch.cat([emb, self.extra(t)], dim=-1)                # (B,T,D)
        return emb


class MMProjector(nn.Module):
    """
    Simplified Spatial-Temporal attention projector with LearnableSinTimeEncoding.

    x:
      - (B, N, D)
      - (B, T, N, D)

    3D: spatial attn -> mean(N) -> proj
    4D: add time enc -> spatial attn per time -> mean(N) -> temporal attn -> mean(T) -> proj
    """
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2, use_time_encoding: bool = True):
        super().__init__()
        self.use_time_encoding = use_time_encoding
        self.time_enc = LearnableSinTimeEncoding(in_dim) if use_time_encoding else None

        self.spatial_attn = QKVAttention(d_model=in_dim, dropout=dropout)
        self.temporal_attn = QKVAttention(d_model=in_dim, dropout=dropout)

        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor, time: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() == 3:
            # (B,N,D)
            x = self.spatial_attn(x, x, x)   # (B,N,D)
            x = x.mean(dim=1)                # (B,D)

            x = self.proj(x)                 # (B,out)
            return x

        if x.dim() != 4:
            raise ValueError(f"MMProjector expects (B,N,D) or (B,T,N,D), got {tuple(x.shape)}")

        B, T, N, D = x.shape

        if self.use_time_encoding and (time is not None):
            if time.dim() != 2 or time.shape[0] != B or time.shape[1] != T:
                raise ValueError(f"time must be (B,T) matching x, got time={tuple(time.shape)} x={tuple(x.shape)}")
            x = x + self.time_enc(time)[:, :, None, :]    # (B,T,N,D)

        x = x.reshape(B * T, N, D)                        # (B*T,N,D)
        x = self.spatial_attn(x, x, x)                    # (B*T,N,D)
        x = x.mean(dim=1)                                 # (B*T,D)
        x = x.reshape(B, T, D)                            # (B,T,D)

        x = self.temporal_attn(x, x, x)                   # (B,T,D)
        x = x.mean(dim=1)                                 # (B,D)

        x = self.proj(x)                                  # (B,out)
        return x


class MMSwAVPrototype(nn.Module):
    def __init__(
        self,
        d_proto: int = 1024,
        memory_len: int = 8,
        num_views: int = 2,
        mm_dim: int = 512,
        text_dim: int = 768,
        noise_std: float = 0.2,
        feat_drop_rate: float = 0.5,

        # txt prototypes EMA update
        txt_momentum: float = 0.999,
        use_sinkhorn_for_txt: bool = True,

        # confidence gate: normalized entropy
        conf_temperature: float = 0.1,
        entropy_thres: float = 0.9,

        # projector
        dropout: float = 0.5,
        use_time_encoding: bool = True,

        # txt loss = recon + assignment consistency
        lambda_txt_recon: float = 1.0,
        lambda_txt_align: float = 1.0,
        tau_txt: float = 0.1,
    ):
        super().__init__()
        assert memory_len >= 1, "memory_len must be >= 1"
        assert num_views == 2, "This simplified version assumes num_views=2 (orig + augmented)."

        self.d_proto = d_proto
        self.memory_len = memory_len
        self.num_views = num_views

        self.noise_std = noise_std
        self.feat_dropout = nn.Dropout(p=feat_drop_rate)

        # mm -> text_dim token space
        self.pre_mm_proj = nn.Sequential(
            nn.LayerNorm(mm_dim),
            nn.Linear(mm_dim, text_dim),
            nn.GELU(),
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, text_dim),
        )

        # SwAV prototypes (learnable by grad)
        self.prototype = nn.Parameter(torch.randn(d_proto, memory_len))

        # project mm tokens into d_proto vector for clustering (mm-only)
        self.mm_proj = MMProjector(in_dim=text_dim, out_dim=d_proto, dropout=dropout, use_time_encoding=use_time_encoding)

        # pool text tokens into text_dim vector (for updating txt_prototypes)
        self.txt_pool = MMProjector(in_dim=text_dim, out_dim=d_proto, dropout=dropout, use_time_encoding=use_time_encoding)

        # txt prototypes (EMA buffer)
        self.register_buffer("txt_prototypes", F.normalize(torch.randn(memory_len, d_proto), dim=1))

        self.txt_momentum = txt_momentum
        self.use_sinkhorn_for_txt = use_sinkhorn_for_txt

        self.conf_temperature = conf_temperature
        self.entropy_thres = entropy_thres

        self.lambda_txt_recon = lambda_txt_recon
        self.lambda_txt_align = lambda_txt_align
        self.tau_txt = tau_txt

    def _augment_view(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feat_dropout(x)
        x = x + torch.randn_like(x) * self.noise_std
        return x

    def get_prototype_scores(self, embd: torch.Tensor) -> torch.Tensor:
        # embd: (B, d_proto)
        embd = F.normalize(embd, dim=1, p=2)
        with torch.no_grad():
            self.prototype.data = F.normalize(self.prototype.data, dim=0, p=2)
        return embd @ self.prototype  # (B, K)

    def swav_loss(self, scores: torch.Tensor) -> torch.Tensor:
        """
        scores: (2B, K)
        """
        bs = scores.size(0) // 2
        temperature = 0.1
        loss = 0.0

        for crop_id in range(self.num_views):
            with torch.no_grad():
                out = scores[bs * crop_id: bs * (crop_id + 1)].detach()  # (B,K)
                q = sinkhorn_knopp(out)                                   # (B,K)

            # swapped prediction to the other view
            other = 1 - crop_id
            x = scores[bs * other: bs * (other + 1)] / temperature
            loss -= torch.mean(torch.sum(q * F.log_softmax(x, dim=1), dim=1))

        loss /= self.num_views
        return loss

    def get_assignment(self, scores: torch.Tensor, bs: int) -> torch.Tensor:
        # routing assignment uses view1 only
        return F.softmax(scores[:bs], dim=1)

    def _entropy_keep_mask(self, p: torch.Tensor) -> torch.Tensor:
        """
        p: (B,K) probability
        keep if normalized entropy < entropy_thres
        """
        eps = 1e-12
        K = p.size(1)
        ent = -(p * (p + eps).log()).sum(dim=1)                 # (B,)
        ent_norm = ent / (math.log(K) + 1e-12)                  # (B,) in [0,1]
        return ent_norm < self.entropy_thres

    @torch.no_grad()
    def _update_txt_prototypes(self, txt_vec: torch.Tensor, q: torch.Tensor):
        """
        txt_vec: (B, Dtxt)
        q: (B, K)
        """
        txt_vec = F.normalize(txt_vec, dim=1)
        weight_sum = q.sum(dim=0)                               # (K,)
        mean = (q.t() @ txt_vec) / (weight_sum[:, None] + 1e-6) # (K,D)

        upd = weight_sum > 0
        if upd.any():
            m = self.txt_momentum
            newP = self.txt_prototypes.clone()
            newP[upd] = F.normalize(newP[upd] * m + (1 - m) * mean[upd], dim=1)
            self.txt_prototypes.copy_(newP)

    @staticmethod
    def _parse_inputs(embds) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if not isinstance(embds, (tuple, list)):
            raise TypeError(
                "MMSwAVPrototype.forward expects tuple/list input: (mm_q, time) or (mm_q, time, txt_q)."
            )
        if len(embds) == 2:
            mm_q, time = embds
            txt_q = None
        elif len(embds) == 3:
            mm_q, time, txt_q = embds
        else:
            raise ValueError(
                "MMSwAVPrototype.forward expects (mm_q, time) or (mm_q, time, txt_q)."
            )
        return mm_q, time, txt_q

    def forward(self, embds):
        """
        embds supports:
          - (mm_q, time)
          - (mm_q, time, txt_q)

        Shapes:
          mm_q:  (B,N_mm,mm_dim) or (B,T,N_mm,mm_dim)
          time:  (B,T)
          txt_q: (B,N_txt,text_dim) or (B,T,N_txt,text_dim) or None
        """
        mm_q, time, txt_q = self._parse_inputs(embds)

        res = {
            "prototype": self.prototype,
            "txt_prototypes": self.txt_prototypes,
            "mm_key": None,
            "swav_assignment": None,
            "swav_loss": mm_q.new_tensor(0.0),
            "txt_loss": mm_q.new_tensor(0.0),
            "keep_mask": None,
        }

        # --- mm-only tokens for clustering ---
        mm_tokens = self.pre_mm_proj(mm_q)

        if self.training:
            bs = mm_tokens.shape[0]

            view1 = mm_tokens
            view2 = self._augment_view(view1)
            embd = torch.cat([view1, view2], dim=0)

            time2 = None
            if time is not None:
                time2 = torch.cat([time, time], dim=0)

            mm_key = self.mm_proj(embd, time=time2)              # (2B,d_proto)
            scores = self.get_prototype_scores(mm_key)           # (2B,K)

            res["swav_loss"] = self.swav_loss(scores)
            res["mm_key"] = mm_key[:bs]
            res["swav_assignment"] = self.get_assignment(scores, bs)

            # --- entropy keep mask (B1) ---
            p_conf = F.softmax(scores[:bs].detach() / self.conf_temperature, dim=1)  # (B,K)
            keep = self._entropy_keep_mask(p_conf)                                   # (B,)
            res["keep_mask"] = keep

            # --- txt prototypes EMA update + txt_loss (optional) ---
            if txt_q is not None:
                txt_vec = self.txt_pool(txt_q, time=time)   # (B,text_dim)

                if self.use_sinkhorn_for_txt:
                    q_upd = sinkhorn_knopp(scores[:bs].detach())   # (B,K)
                else:
                    q_upd = res["swav_assignment"].detach()

                if keep.any():
                    """
                    Idea: make txt_vec fit the mixed vector read from txt_prototypes
                    using the soft assignment from the multimodal branch.
                    """
                    # EMA update (no grad)
                    self._update_txt_prototypes(txt_vec[keep].detach(), q_upd[keep].detach())

                    # ===== (1) recon term: make txt_vec fit q_upd@txtP =====
                    pred_txt = q_upd[keep].detach() @ self.txt_prototypes.detach()  # (B_keep, D)
                    pred_txt = F.normalize(pred_txt, dim=1)
                    tgt_txt = F.normalize(txt_vec[keep], dim=1)
                    recon_loss = 1.0 - (pred_txt * tgt_txt).sum(dim=1).mean()

                    # ===== (2) alignment loss: make the text assignment match q_upd =====
                    # teacher q: stopgrad
                    q = q_upd[keep].detach()  # (B_keep, K)

                    # student p_txt: computed from similarities between txt_vec and txt_prototypes
                    txt_vec_n = F.normalize(txt_vec[keep], dim=1)  # (B_keep, D)
                    txtP_n = F.normalize(self.txt_prototypes.detach(), dim=1)  # (K, D)
                    logits_txt = (txt_vec_n @ txtP_n.t()) / self.tau_txt  # (B_keep, K)
                    logp_txt = F.log_softmax(logits_txt, dim=1)  # log p_txt

                    align_loss = -(q * logp_txt).sum(dim=1).mean()  # CE(q, p_txt)

                    txt_loss = self.lambda_txt_recon * recon_loss + self.lambda_txt_align * align_loss

                    res["txt_loss"] = txt_loss
                else:
                    res["txt_loss"] = txt_vec.new_tensor(0.0)

        else:
            with torch.no_grad():
                bs = mm_tokens.shape[0]
                mm_key = self.mm_proj(mm_tokens, time=time)
                scores = self.get_prototype_scores(mm_key)
                res["mm_key"] = mm_key
                res["swav_assignment"] = self.get_assignment(scores, bs)

        return res


class DPMRouter(nn.Module):
    def __init__(
            self,
            d_proto=1024,
            memory_len=64,
            tau_gate=1.5,
            m_ratio=0.25,
            w_gate_budget=1e-2,
            w_gate_sharp = 1e-2,
            eps = 1e-6,
    ):
        super().__init__()
        self.gate_router = nn.Sequential(
            nn.LayerNorm(d_proto),
            nn.Linear(d_proto, d_proto),
            nn.GELU(),
            nn.Linear(d_proto, memory_len, bias=True),
        )
        self.tau_gate = tau_gate
        self.m_ratio = m_ratio
        self.w_gate_budget = w_gate_budget
        self.memory_len = memory_len
        self.eps = eps
        self.w_gate_sharp = w_gate_sharp
        self.__init_router()

    def __init_router(self):
        with torch.no_grad():
            last = self.gate_router[-1]  # Linear(..., memory_len)
            last.bias.fill_(self.tau_gate * math.log(self.m_ratio / (1 - self.m_ratio)))  # ~ -1.10
    def forward(self, mm_key):
        logits_g = self.gate_router(mm_key)              # (B,K)
        g = torch.sigmoid(logits_g / self.tau_gate)      # (B,K) independent

        # budget term - control average using rate
        loss_budget = self.w_gate_budget * ((g.mean(dim=1) - self.m_ratio) ** 2 ).mean()

        # Binarization term: minimize Bernoulli entropy to push g toward {0, 1}.
        ent = -(g * torch.log(g + self.eps) + (1 - g) * torch.log(1 - g + self.eps))  # (B,K)
        loss_sharp = self.w_gate_sharp * ent.mean()

        return logits_g, g, loss_budget+loss_sharp


class DPMNet(nn.Module):
    def __init__(
        self,
        d_proto=1024,
        memory_len=64,
        num_views=2,
        mm_dim=512,
        text_dim=768,
        noise_std=0.2,
        feat_drop_rate=0.5,
        tau_gate=1.5,
        m_ratio=0.25,  # target m = memory_len * 0.25
        w_swav: float = 1.0,
        w_txt: float = 1.0,
        w_gate_budget: float = 1e-2,
        w_gate_sharp: float = 1e-2,
        use_text_memory: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.use_text_memory = use_text_memory
        self.mcn = MMSwAVPrototype(
            d_proto=d_proto,
            memory_len=memory_len,
            num_views=num_views,
            mm_dim=mm_dim,
            text_dim=text_dim,
            noise_std=noise_std,
            feat_drop_rate=feat_drop_rate,
        )
        # learnable router
        self.router = DPMRouter(
            m_ratio=m_ratio,
            d_proto=d_proto,
            memory_len=memory_len,
            tau_gate=tau_gate,
            w_gate_budget=w_gate_budget,
            w_gate_sharp=w_gate_sharp
        )
        _mem_dim = 2 * d_proto if use_text_memory else d_proto
        self.null_token = nn.Parameter(torch.zeros(1, 1, _mem_dim))

        self.w_swav = w_swav
        self.w_txt = w_txt

        self.summary_ln = nn.LayerNorm(_mem_dim)
    @staticmethod
    def _parse_inputs(embds) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if not isinstance(embds, (tuple, list)):
            raise TypeError(
                "DPMNet.forward expects tuple/list input: (mm_q, time) or (mm_q, time, txt_q)."
            )
        if len(embds) == 2:
            mm_q, time = embds
            txt_q = None
        elif len(embds) == 3:
            mm_q, time, txt_q = embds
        else:
            raise ValueError(
                "DPMNet.forward expects (mm_q, time) or (mm_q, time, txt_q)."
            )
        return mm_q, time, txt_q

    def forward(self, embds):
        mm_q, time, txt_q = self._parse_inputs(embds)
        res = self.mcn((mm_q, time, txt_q))

        mm_memory = res["prototype"].T.detach()          # (K,d_proto)
        if self.use_text_memory:
            txt_memory = res["txt_prototypes"].detach()    # (K,d_proto)
            memory_bank = torch.cat([mm_memory, txt_memory], dim=1)  # (K,2*d_proto)
            memory_bank = memory_bank / (2.0 ** 0.5)
        else:
            memory_bank = mm_memory                        # (K,d_proto)

        # router over learnable selection
        mm_key = res["mm_key"]  # (B,d_proto)
        router_logits, p_router, loss_budget = self.router(mm_key.detach())  # (B,K)
        # overwrite / expose assignment from router
        res["router_logits"] = router_logits
        res["router_assignment"] = p_router

        B, K = p_router.shape
        memory_bank = memory_bank.unsqueeze(0)  # (1,K,2d)
        p_router = p_router.unsqueeze(-1)  # (B,K,1)
        null = self.null_token.expand(B, K, -1)  # (B,K,2d)

        res["selected"] = self.summary_ln(p_router * memory_bank + (1 - p_router) * null)  # (B,k,2*d_proto) soft-gated tokens for LLM
        res["selected_summary_token"] = self.summary_ln(p_router.squeeze(-1) @ memory_bank.squeeze(0))   # (B,K,2d) -> (B,2d_proto) global routing summarize (like cls token)

        # ---- merged loss ----
        dpm_loss = (
            self.w_swav * res["swav_loss"]
            + self.w_txt * res["txt_loss"]
            + loss_budget
        )
        res["dpm_loss"] = dpm_loss

        return res
