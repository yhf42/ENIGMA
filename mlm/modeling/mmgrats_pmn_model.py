from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers.modeling_outputs import SequenceClassifierOutput

from mlm.encoder.bge_dpm_utils import build_encoder_inputs, load_bge_dpm, parse_encoder_outputs
from mlm.mlp_adapter.adapter import prepare_mm_pmn_tokens
from mlm.mlp_adapter.mlp_adapter import MLPProjector
from mlm.cls.focal_loss import focal_loss_multiclass

@dataclass
class MMConfig:
    encoder_ckpt: str
    enc_output_fn: str = "query"
    enc_time_pos_enc: bool = False
    task_type: str = "sft"
    cls_num_layers: int = 4
    cls_hidden_dim: int = 1024
    cls_num_classes: int = 3
    cls_time_gap_enc: bool = False
    lm_loss_weight: float = 1.0
    cls_loss_weight: float = 1.0
    compute_cls_loss_fn: str = "ce"
    use_encoder_cls_token: bool = False
    pmn_use_text_memory: bool = True


class MMProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = MLPProjector(in_dim, out_dim)

    def forward(self, mm_tokens: torch.Tensor) -> torch.Tensor:
        if mm_tokens.dim() != 3:
            raise ValueError(f"Expected mm_tokens shape (B,L,D), got {mm_tokens.shape}")
        return self.mlp(mm_tokens)


class LayerNormGELUMLP(nn.Module):
    """
    LayerNormGELUMLP for cls head
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, out_dim: int, dropout: float=0.5):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"cls_num_layers must be >= 1, got {num_layers}")

        layers = []
        cur_dim = input_dim
        hidden_layers = max(num_layers - 1, 0)
        for _ in range(hidden_layers):
            layers.append(nn.LayerNorm(cur_dim))
            layers.append(nn.Linear(cur_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            cur_dim = hidden_dim
        layers.append(nn.LayerNorm(cur_dim))
        layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(cur_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MMgratsModelPMN(nn.Module):
    def __init__(self, language_model: nn.Module, tokenizer, mm_cfg: MMConfig):
        super().__init__()

        self.language_model = language_model
        self.tokenizer = tokenizer
        self.mm_cfg = mm_cfg
        self.task_type = str(mm_cfg.task_type or "sft").strip().lower()
        self.cls_time_gap_enc = bool(mm_cfg.cls_time_gap_enc)
        self.lm_loss_weight = float(mm_cfg.lm_loss_weight)
        self.cls_loss_weight = float(mm_cfg.cls_loss_weight)

        # llm info
        if hasattr(language_model, "config"):
            self.config = language_model.config
        if hasattr(language_model, "generation_config"):
            self.generation_config = language_model.generation_config
        if hasattr(language_model, "model_info"):
            self.model_info = language_model.model_info
        if hasattr(language_model, "hf_device_map"):
            self.hf_device_map = language_model.hf_device_map


        if not hasattr(language_model, "config") or not hasattr(language_model.config, "hidden_size"):
            raise ValueError("language_model.config.hidden_size is required")
        hidden_size = language_model.config.hidden_size

        # img and tab encoding dim
        self.mm_encoder, self.mm_encoder_cfg, _ = load_bge_dpm(
            mm_cfg.encoder_ckpt, device="cpu", strict=False,
        )
        graph_model = getattr(self.mm_encoder, "bipartite_graph", None)
        if graph_model is None:
            graph_model = getattr(self.mm_encoder, "graph_model", None)
        graph_out_dim = getattr(graph_model, "graph_latent_dim", None)
        if graph_out_dim is None:
            graph_out_dim = getattr(graph_model, "in_dim", None)
        if graph_out_dim is None:
            raise ValueError("mm_encoder.bipartite_graph.graph_latent_dim or in_dim is required")
        self.mm_in_dim = graph_out_dim
        self.mm_num_tab_tokens = getattr(self.mm_encoder, "num_tabTS", None)
        self.mm_num_img_tokens = getattr(self.mm_encoder, "num_tokens", None)

        if self.mm_num_tab_tokens is None or self.mm_num_img_tokens is None:
            raise ValueError("mm_encoder must expose num_tabTS and num_tokens")
        if not self.mm_cfg.use_encoder_cls_token:  # if use_encoder_cls_token = False, the image token would not contain cls token
            self.mm_num_img_tokens = self.mm_num_img_tokens - 1
        self.mm_expected_tokens = int(self.mm_num_tab_tokens) + int(self.mm_num_img_tokens)
        self._observed_mm_expected_tokens = None

        # mm projector
        self.mm_projector = MMProjector(
            in_dim=self.mm_in_dim,
            out_dim=hidden_size,
        )

        # pmn projector: (B, K, pmn_dim) -> (B, K, hidden_size)
        if mm_cfg.pmn_use_text_memory:
            pmn_dim = 2 * self._cfg_int(self.mm_encoder_cfg, "dpm_d_proto", "pmn_d_proto", 512)
        else:
            pmn_dim = self._cfg_int(self.mm_encoder_cfg, "dpm_d_proto", "pmn_d_proto", 512)
        self.pmn_projector = MMProjector(
            in_dim=pmn_dim,
            out_dim=hidden_size,
        )

        self.projector_requires_grad = None
        self.mm_token_id = None
        self.pm_token_id = None

        self.cls_head = None
        self.mmcls_projector = None
        self.time_gap_proj = None
        self.cls_loss_fn = None
        self.cls_loss_enabled = bool(self.task_type == "cls")
        self.latest_loss_dict: Dict[str, Optional[float]] = {}
        if self.task_type == "cls":
            # 1. load cls prediction head (output of llm)
            self.cls_head = LayerNormGELUMLP(
                input_dim=hidden_size,
                hidden_dim=int(mm_cfg.cls_hidden_dim),
                num_layers=int(mm_cfg.cls_num_layers),
                out_dim=int(mm_cfg.cls_num_classes),
            )
            # 2. load cls token projector (input of llm)
            self.mmcls_projector = nn.Sequential(
                nn.LayerNorm(self.mm_in_dim),
                nn.Linear(self.mm_in_dim, hidden_size),
            )
            if self.cls_time_gap_enc:
                self.time_gap_proj = nn.Linear(1, self.mm_in_dim)
            compute_cls_loss_fn = str(mm_cfg.compute_cls_loss_fn or "ce").strip().lower()
            if compute_cls_loss_fn == "ce":
                self.cls_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)  # keep current default behavior
            elif compute_cls_loss_fn == "focal":
                self.cls_loss_fn = focal_loss_multiclass
            else:
                raise ValueError(
                    f"Unsupported mm.compute_cls_loss_fn={mm_cfg.compute_cls_loss_fn!r}; expected 'ce' or 'focal'."
                )

    @staticmethod
    def _get_dpm_module(encoder):
        return getattr(encoder, "dpm", None) or getattr(encoder, "pmn", None)

    @staticmethod
    def _cfg_int(cfg, new_name: str, old_name: str, default: int) -> int:
        if new_name in cfg:
            return int(cfg[new_name])
        if old_name in cfg:
            return int(cfg[old_name])
        return int(default)

    def set_special_token_ids(self, mm_token_id: int, pm_token_id: int) -> None:
        self.mm_token_id = mm_token_id
        self.pm_token_id = pm_token_id

    def set_projector_requires_grad(self, flag: bool) -> None:
        self.projector_requires_grad = bool(flag)
        if self.mm_projector is not None:
            for p in self.mm_projector.parameters():
                p.requires_grad_(self.projector_requires_grad)
        if self.pmn_projector is not None:
            for p in self.pmn_projector.parameters():
                p.requires_grad_(self.projector_requires_grad)
        dpm = self._get_dpm_module(self.mm_encoder)
        if dpm is not None and hasattr(dpm, "router"):
            for p in dpm.router.parameters():
                p.requires_grad_(self.projector_requires_grad)

    def set_cls_loss_enabled(self, flag: bool) -> None:
        self.cls_loss_enabled = bool(flag)

    def _encode_mm(self, mm_inputs: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
        if next(self.mm_encoder.parameters()).device != device:
            self.mm_encoder = self.mm_encoder.to(device)
        enc_inputs = build_encoder_inputs(mm_inputs, self.mm_encoder_cfg, device)
        # 1. forward mmencoder
        enc_out = self.mm_encoder(
            **enc_inputs,
            return_all=True,
            use_encoder_cls_token=self.mm_cfg.use_encoder_cls_token,
        )
        # 2. prepare mm_embd for llm's input (select: query time / cls token)
        parsed = parse_encoder_outputs(
            enc_out,
            enc_inputs,
            self.mm_cfg.enc_output_fn,
            use_encoder_cls_token=self.mm_cfg.use_encoder_cls_token,
        )
        # 3. check the shape of mm_embd
        mm_embd = parsed["mm_embd"]
        if mm_embd.dim() != 4:
            raise ValueError(f"Expected mm_embd shape (B,T,N,D), got {mm_embd.shape}")
        observed_tokens = int(mm_embd.shape[2])
        if self._observed_mm_expected_tokens is None:
            self._observed_mm_expected_tokens = observed_tokens
            if observed_tokens != int(self.mm_expected_tokens):
                print(
                    "[MMgratsModelPMN] encoder token count inferred from first batch: "
                    f"{observed_tokens} (metadata estimate was {self.mm_expected_tokens})"
                )
            self.mm_expected_tokens = observed_tokens
        if observed_tokens != int(self.mm_expected_tokens):
            raise ValueError(
                f"Unexpected mm token count: got {observed_tokens}, expected {self.mm_expected_tokens}"
            )
        return parsed

    @staticmethod
    def _extract_cls_labels(mm_inputs: Optional[Dict[str, torch.Tensor]], device: torch.device) -> Optional[torch.Tensor]:
        # taking the last visit as prediction target
        labels = mm_inputs.get("label")
        labels = torch.as_tensor(labels,device=device)
        if labels.dim() == 0:
            labels = labels.unsqueeze(0)
        if labels.dim() > 1:
            labels = labels[:, -1]
        return labels.long()

    @staticmethod
    def _select_last_valid_hidden(last_hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        bsz, seq_len, _ = last_hidden.shape
        if seq_len <= 0:
            raise ValueError("last_hidden must contain at least one token")
        if attention_mask is None:
            last_idx = torch.full(
                (bsz,),
                seq_len - 1,
                dtype=torch.long,
                device=last_hidden.device,
            )
        else:
            if attention_mask.dim() != 2:
                raise ValueError(f"attention_mask must be 2D, got shape={tuple(attention_mask.shape)}")
            valid_len = attention_mask.to(device=last_hidden.device).long().sum(dim=1)
            if torch.any(valid_len <= 0):
                raise ValueError("attention_mask contains empty sequence; cannot pick last valid token")
            last_idx = valid_len - 1
        batch_idx = torch.arange(bsz, device=last_hidden.device)
        return last_hidden[batch_idx, last_idx, :]

    def _select_anchor_hidden(
        self,
        last_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        mmcls_positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if mmcls_positions is None:
            return self._select_last_valid_hidden(last_hidden, attention_mask)

        positions = mmcls_positions.to(device=last_hidden.device).long()
        if positions.dim() != 1 or positions.shape[0] != last_hidden.shape[0]:
            raise ValueError(
                f"mmcls_positions shape mismatch: got {tuple(positions.shape)}, "
                f"expected ({last_hidden.shape[0]},)"
            )

        valid = positions >= 0
        if not torch.any(valid):
            raise ValueError("No cls query position found in cls batch.")
        if torch.any(~valid):
            raise ValueError("Missing cls query position for part of the cls batch.")

        seq_len = last_hidden.shape[1]
        positions = positions.clamp(min=0, max=max(seq_len - 1, 0))
        batch_idx = torch.arange(last_hidden.shape[0], device=last_hidden.device)
        return last_hidden[batch_idx, positions, :]


    def _build_mmcls_anchor(
        self,
        mm_outputs: Dict[str, torch.Tensor],
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        # 1. take encoder's cls token
        if self.mmcls_projector is None:
            raise ValueError("mmcls_projector is not initialized for cls task")
        cls_token = mm_outputs.get("cls_token")
        if cls_token is None:
            raise ValueError("mm_outputs does not contain encoder cls_token for cls anchor construction.")
        if cls_token.dim() == 3 and cls_token.shape[1] == 1:
            cls_token = cls_token.squeeze(dim=1)
        if next(self.mmcls_projector.parameters()).device != target_device:
            self.mmcls_projector = self.mmcls_projector.to(target_device)
        proj_param = next(self.mmcls_projector.parameters())
        cls_token = cls_token.to(device=target_device, dtype=proj_param.dtype)

        if self.cls_time_gap_enc:
            time = mm_outputs.get("time")
            if time is None:
                raise ValueError("mm_outputs must contain time when cls_time_gap_enc=true.")
            if time.dim() != 2:
                raise ValueError(f"mm_outputs['time'] must be 2D (B,T), got {tuple(time.shape)}")
            if time.shape[1] < 2:
                raise ValueError(
                    "cls_time_gap_enc=true requires at least two timesteps to compute (last - second_last)."
                )
            if self.time_gap_proj is None:
                raise ValueError("time_gap_proj is not initialized when cls_time_gap_enc=true.")
            if next(self.time_gap_proj.parameters()).device != target_device:
                self.time_gap_proj = self.time_gap_proj.to(target_device)
            time_gap = (time[:, -1] - time[:, -2]).unsqueeze(-1).to(device=target_device, dtype=proj_param.dtype)
            time_gap_enc = torch.sin(self.time_gap_proj(time_gap))
            cls_token = cls_token + time_gap_enc
        mmcls_vec = self.mmcls_projector(cls_token)
        return mmcls_vec.to(dtype=target_dtype)

    def _forward_cls(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        mm_inputs: Optional[Dict[str, torch.Tensor]],
        mmcls_positions: Optional[torch.Tensor],
        **kwargs,
    ):
        if self.cls_head is None or self.cls_loss_fn is None:
            raise ValueError("Classification head is not initialized for cls task")
        # 1. load llm configs
        lm_kwargs = dict(kwargs)
        lm_kwargs["output_hidden_states"] = True
        lm_kwargs["return_dict"] = True
        # 2. forward llm
        lm_outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **lm_kwargs,
        )
        # 3. take the last hidden status for cls_head input
        last_hidden = lm_outputs.hidden_states[-1]
        if mmcls_positions is None:
            raise ValueError("cls task requires mmcls_positions from tail-appended cls query.")
        cls_hidden = self._select_anchor_hidden(last_hidden, attention_mask, mmcls_positions)
        head_param = next(self.cls_head.parameters())
        if head_param.device != cls_hidden.device or head_param.dtype != cls_hidden.dtype:
            self.cls_head = self.cls_head.to(device=cls_hidden.device, dtype=cls_hidden.dtype)
        # 4. forward cls head and predict prob
        cls_logits = self.cls_head(cls_hidden)
        cls_probs = torch.softmax(cls_logits, dim=-1)

        cls_labels = self._extract_cls_labels(mm_inputs, cls_logits.device)
        cls_loss = None
        if self.cls_loss_enabled:
            if cls_labels is not None:
                cls_loss = self.cls_loss_fn(cls_logits, cls_labels)
            elif self.training:
                raise ValueError("Classification training requires mm_inputs['label'] to compute CE loss.")

        lm_loss = getattr(lm_outputs, "loss", None)
        if lm_loss is None and self.training:
            raise ValueError("Classification training also requires LM labels to compute lm_loss.")

        total_loss = None
        if lm_loss is not None and cls_loss is not None:
            total_loss = self.lm_loss_weight * lm_loss + self.cls_loss_weight * cls_loss
        elif lm_loss is not None:
            total_loss = self.lm_loss_weight * lm_loss
        elif cls_loss is not None:
            total_loss = self.cls_loss_weight * cls_loss

        def _to_float(x: Optional[torch.Tensor]) -> Optional[float]:
            if x is None:
                return None
            if not torch.is_tensor(x):
                return float(x)
            return float(x.detach().item())

        self.latest_loss_dict = {
            "lm_loss": _to_float(lm_loss),
            "cls_loss": _to_float(cls_loss),
            "total_loss": _to_float(total_loss),
        }

        output = SequenceClassifierOutput(
            loss=total_loss,
            logits=cls_logits,
            hidden_states=lm_outputs.hidden_states,
            attentions=getattr(lm_outputs, "attentions", None),
        )
        output["cls_logits"] = cls_logits
        output["cls_probs"] = cls_probs
        output["cls_labels"] = cls_labels
        output["lm_logits"] = getattr(lm_outputs, "logits", None)
        output["lm_loss"] = lm_loss
        output["cls_loss"] = cls_loss
        output["total_loss"] = total_loss
        return output

    def _expand_with_mm_tokens(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        mm_tokens: torch.Tensor,
        pmn_tokens: Optional[torch.Tensor] = None,
        mmcls_vec: Optional[torch.Tensor] = None,
        append_cls_query: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        bsz, seq_len, hidden = inputs_embeds.shape
        use_cls_query = self.task_type == "cls" and bool(append_cls_query)
        mm_id = self.mm_token_id
        pm_id = self.pm_token_id
        if mm_id is None:
            if use_cls_query:
                raise ValueError("cls task requires a valid <mm> token id.")
            return inputs_embeds, attention_mask, labels, None
        if use_cls_query:
            if mmcls_vec is None:
                raise ValueError("cls task requires mmcls_vec for query append.")
            if mmcls_vec.dim() != 2 or mmcls_vec.shape[0] != bsz:
                raise ValueError(
                    f"mmcls_vec shape mismatch: got {tuple(mmcls_vec.shape)}, expected ({bsz}, hidden_size)."
                )

        new_embeds = []
        new_masks = []
        new_labels = []
        mmcls_positions = (
            torch.full((bsz,), -1, dtype=torch.long, device=inputs_embeds.device)
            if use_cls_query
            else None
        )
        max_len = 0

        for b in range(bsz):
            pieces = []
            mask_pieces = []
            label_pieces = []
            for i in range(seq_len):
                token_id = int(input_ids[b, i].item())
                if token_id == mm_id:
                    tokens = mm_tokens[b]
                    pieces.append(tokens)
                    mask_pieces.append(torch.ones(tokens.shape[0], device=inputs_embeds.device))
                    if labels is not None:
                        label_pieces.append(
                            torch.full((tokens.shape[0],), -100, device=inputs_embeds.device, dtype=torch.long)
                        )
                elif pm_id is not None and token_id == pm_id and pmn_tokens is not None:
                    tokens = pmn_tokens[b]
                    pieces.append(tokens)
                    mask_pieces.append(torch.ones(tokens.shape[0], device=inputs_embeds.device))
                    if labels is not None:
                        label_pieces.append(
                            torch.full((tokens.shape[0],), -100, device=inputs_embeds.device, dtype=torch.long)
                        )
                else:
                    pieces.append(inputs_embeds[b, i : i + 1])
                    if attention_mask is not None:
                        mask_pieces.append(attention_mask[b, i : i + 1])
                    else:
                        mask_pieces.append(torch.ones(1, device=inputs_embeds.device))
                    if labels is not None:
                        label_pieces.append(labels[b, i : i + 1])

            embeds_b = torch.cat(pieces, dim=0)
            masks_b = torch.cat(mask_pieces, dim=0)
            labels_b = torch.cat(label_pieces, dim=0) if labels is not None else None

            if use_cls_query:
                if mmcls_vec is None:
                    raise ValueError("cls task requires mmcls_vec for query append.")
                cls_query_b = mmcls_vec[b : b + 1]
                embeds_b = torch.cat([embeds_b, cls_query_b], dim=0)
                masks_b = torch.cat([masks_b, torch.ones(1, device=inputs_embeds.device, dtype=masks_b.dtype)], dim=0)
                if labels_b is not None:
                    labels_b = torch.cat(
                        [labels_b, torch.full((1,), -100, device=inputs_embeds.device, dtype=torch.long)],
                        dim=0,
                    )
                if mmcls_positions is not None:
                    mmcls_positions[b] = embeds_b.shape[0] - 1

            max_len = max(max_len, embeds_b.shape[0])
            new_embeds.append(embeds_b)
            new_masks.append(masks_b)
            if labels is not None:
                new_labels.append(labels_b)

        padded_embeds = inputs_embeds.new_zeros((bsz, max_len, hidden))
        padded_masks = inputs_embeds.new_zeros((bsz, max_len), dtype=torch.long)
        padded_labels = None
        if labels is not None:
            padded_labels = inputs_embeds.new_full((bsz, max_len), -100, dtype=torch.long)

        for b in range(bsz):
            cur_len = new_embeds[b].shape[0]
            padded_embeds[b, :cur_len] = new_embeds[b]
            padded_masks[b, :cur_len] = new_masks[b]
            if labels is not None:
                padded_labels[b, :cur_len] = new_labels[b]

        if not use_cls_query:
            mmcls_positions = None
        return padded_embeds, padded_masks, padded_labels, mmcls_positions

    @staticmethod
    def _get_cache_seq_len(past_key_values) -> int:
        if past_key_values is None:
            return 0
        if hasattr(past_key_values, "get_seq_length"):
            return int(past_key_values.get_seq_length())
        if isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0:
            first = past_key_values[0]
            if isinstance(first, (list, tuple)) and len(first) > 0:
                return int(first[0].shape[2])
        return 0

    @staticmethod
    def _extract_sequences_tensor(output: Any) -> torch.Tensor:
        sequences = output
        if isinstance(output, dict):
            sequences = output.get("sequences")
        elif hasattr(output, "sequences"):
            sequences = output.sequences
        if sequences is None:
            raise ValueError("generate output does not contain sequences")
        if not torch.is_tensor(sequences):
            sequences = torch.tensor(sequences)
        if sequences.dim() == 1:
            sequences = sequences.unsqueeze(0)
        if sequences.dim() != 2:
            raise ValueError(f"Expected generated sequences shape (B,L), got {tuple(sequences.shape)}")
        return sequences

    @staticmethod
    def _build_generated_mask(generated_ids: torch.Tensor, pad_token_id: Optional[int]) -> torch.Tensor:
        if generated_ids.dim() != 2:
            raise ValueError(f"generated_ids must be 2D, got {tuple(generated_ids.shape)}")
        if pad_token_id is None:
            return torch.ones_like(generated_ids, dtype=torch.long)
        mask = (generated_ids != int(pad_token_id)).long()
        # Keep at least one generated step to avoid empty tail.
        zero_rows = mask.sum(dim=1) <= 0
        if torch.any(zero_rows):
            mask[zero_rows, 0] = 1
        return mask

    def _append_generated_and_cls_query(
        self,
        stage1_embeds: torch.Tensor,
        stage1_attention_mask: torch.Tensor,
        generated_embeds: torch.Tensor,
        generated_mask: torch.Tensor,
        cls_query: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, hidden = stage1_embeds.shape
        if generated_embeds.dim() != 3 or generated_embeds.shape[0] != bsz:
            raise ValueError(
                f"generated_embeds shape mismatch: got {tuple(generated_embeds.shape)}, expected ({bsz},L,{hidden})"
            )
        if generated_mask.shape[:2] != generated_embeds.shape[:2]:
            raise ValueError(
                f"generated_mask shape mismatch: got {tuple(generated_mask.shape)}, "
                f"expected {tuple(generated_embeds.shape[:2])}"
            )
        if cls_query.dim() != 2 or cls_query.shape[0] != bsz:
            raise ValueError(f"cls_query shape mismatch: got {tuple(cls_query.shape)}, expected ({bsz},{hidden})")

        stage1_lens = stage1_attention_mask.long().sum(dim=1).clamp_min(0)
        gen_lens = generated_mask.long().sum(dim=1).clamp_min(1)
        total_lens = stage1_lens + gen_lens + 1

        max_len = int(total_lens.max().item())
        out_embeds = stage1_embeds.new_zeros((bsz, max_len, hidden))
        out_masks = torch.zeros((bsz, max_len), dtype=torch.long, device=stage1_embeds.device)
        mmcls_positions = (total_lens - 1).to(dtype=torch.long, device=stage1_embeds.device)

        # Fill each row by slicing to avoid per-sample torch.cat and extra intermediate buffers.
        for b in range(bsz):
            s1 = int(stage1_lens[b].item())
            g1 = int(gen_lens[b].item())
            pos = s1
            if s1 > 0:
                out_embeds[b, :s1] = stage1_embeds[b, :s1]
            if g1 > 0:
                out_embeds[b, pos : pos + g1] = generated_embeds[b, :g1]
                pos += g1
            out_embeds[b, pos] = cls_query[b]
            out_masks[b, : pos + 1] = 1

        return out_embeds, out_masks, mmcls_positions

    def two_stage_cls_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        mm_inputs: Optional[Dict[str, torch.Tensor]],
        **generate_kwargs,
    ):
        if self.task_type != "cls":
            raise ValueError(f"two_stage_cls_forward only supports cls task, got task_type={self.task_type!r}")
        if self.cls_head is None:
            raise ValueError("two_stage_cls_forward requires cls_head for cls task.")

        if input_ids is None:
            raise ValueError("two_stage_cls_forward requires input_ids.")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
        mm_outputs = self._encode_mm(mm_inputs, inputs_embeds.device)
        if next(self.mm_projector.parameters()).device != inputs_embeds.device:
            self.mm_projector = self.mm_projector.to(inputs_embeds.device)
        if next(self.pmn_projector.parameters()).device != inputs_embeds.device:
            self.pmn_projector = self.pmn_projector.to(inputs_embeds.device)
        mm_pmn_tokens = prepare_mm_pmn_tokens(
            mm_outputs,
            mm_projector=self.mm_projector,
            pmn_projector=self.pmn_projector,
            enc_time_pos_enc=bool(self.mm_cfg.enc_time_pos_enc),
            target_dtype=inputs_embeds.dtype,
        )
        stage1_embeds, stage1_masks, _, _ = self._expand_with_mm_tokens(
            input_ids,
            inputs_embeds,
            attention_mask,
            None,
            mm_pmn_tokens.mm_tokens,
            pmn_tokens=mm_pmn_tokens.pmn_tokens,
            mmcls_vec=None,
            append_cls_query=False,
        )

        if "inputs_embeds" in generate_kwargs:
            generate_kwargs.pop("inputs_embeds")
        generate_kwargs["return_dict_in_generate"] = True
        generate_kwargs["use_cache"] = True
        generated = self.language_model.generate(
            inputs_embeds=stage1_embeds,
            attention_mask=stage1_masks,
            **generate_kwargs,
        )
        past_key_values = getattr(generated, "past_key_values", None)
        generated_ids = self._extract_sequences_tensor(generated).to(stage1_embeds.device)
        if generated_ids.shape[0] != stage1_embeds.shape[0]:
            raise ValueError(
                "two_stage_cls_forward got mismatched generated batch size: "
                f"generated={generated_ids.shape[0]} stage1={stage1_embeds.shape[0]}"
            )

        pad_token_id = getattr(self.tokenizer, "pad_token_id", None) if self.tokenizer is not None else None
        generated_mask = self._build_generated_mask(generated_ids, pad_token_id=pad_token_id).to(stage1_embeds.device)

        cls_query = self._build_mmcls_anchor(
            mm_outputs=mm_outputs,
            target_device=stage1_embeds.device,
            target_dtype=stage1_embeds.dtype,
        )

        if past_key_values is not None:
            # ---- Optimized path: reuse KV cache, forward only cls_query (1 token) ----
            cls_query_embeds = cls_query.unsqueeze(1)

            cache_seq_len = self._get_cache_seq_len(past_key_values)
            stage1_len = stage1_masks.shape[1]
            gen_len = generated_mask.shape[1]
            bsz = stage1_embeds.shape[0]
            full_mask = torch.zeros(
                bsz, cache_seq_len + 1,
                dtype=torch.long, device=stage1_embeds.device,
            )
            full_mask[:, :stage1_len] = stage1_masks
            full_mask[:, stage1_len:stage1_len + gen_len] = generated_mask
            full_mask[:, -1] = 1

            if self.cls_head is None or self.cls_loss_fn is None:
                raise ValueError("Classification head is not initialized for cls task")
            lm_outputs = self.language_model(
                inputs_embeds=cls_query_embeds,
                past_key_values=past_key_values,
                attention_mask=full_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            cls_hidden = lm_outputs.hidden_states[-1][:, 0, :]

            head_param = next(self.cls_head.parameters())
            if head_param.device != cls_hidden.device or head_param.dtype != cls_hidden.dtype:
                self.cls_head = self.cls_head.to(device=cls_hidden.device, dtype=cls_hidden.dtype)
            cls_logits = self.cls_head(cls_hidden)
            cls_probs = torch.softmax(cls_logits, dim=-1)
            cls_labels = self._extract_cls_labels(mm_inputs, cls_logits.device)

            cls_loss = None
            if self.cls_loss_enabled and cls_labels is not None:
                cls_loss = self.cls_loss_fn(cls_logits, cls_labels)

            output = SequenceClassifierOutput(
                loss=cls_loss,
                logits=cls_logits,
                hidden_states=lm_outputs.hidden_states,
                attentions=getattr(lm_outputs, "attentions", None),
            )
            output["cls_logits"] = cls_logits
            output["cls_probs"] = cls_probs
            output["cls_labels"] = cls_labels
            output["lm_loss"] = None
            output["cls_loss"] = cls_loss
            output["total_loss"] = cls_loss
        else:
            # ---- Fallback: no cache available, use original full forward ----
            generated_embeds = self.language_model.get_input_embeddings()(generated_ids)
            stage2_embeds, stage2_masks, mmcls_positions = self._append_generated_and_cls_query(
                stage1_embeds=stage1_embeds,
                stage1_attention_mask=stage1_masks,
                generated_embeds=generated_embeds,
                generated_mask=generated_mask,
                cls_query=cls_query,
            )
            output = self._forward_cls(
                inputs_embeds=stage2_embeds,
                attention_mask=stage2_masks,
                labels=None,
                mm_inputs=mm_inputs,
                mmcls_positions=mmcls_positions,
            )

        output["generated_sequences"] = generated_ids
        output["generated"] = generated
        output["stage1_attention_mask"] = stage1_masks
        output["generated_attention_mask"] = generated_mask
        return output

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        mm_inputs: Optional[Dict[str, torch.Tensor]] = None,
        **kwargs,
    ):
        if "inputs_embeds" in kwargs:
            kwargs.pop("inputs_embeds")
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
        mm_outputs = self._encode_mm(mm_inputs, inputs_embeds.device)
        if next(self.mm_projector.parameters()).device != inputs_embeds.device:
            self.mm_projector = self.mm_projector.to(inputs_embeds.device)
        if next(self.pmn_projector.parameters()).device != inputs_embeds.device:
            self.pmn_projector = self.pmn_projector.to(inputs_embeds.device)

        mm_pmn_tokens = prepare_mm_pmn_tokens(
            mm_outputs,
            mm_projector=self.mm_projector,
            pmn_projector=self.pmn_projector,
            enc_time_pos_enc=bool(self.mm_cfg.enc_time_pos_enc),
            target_dtype=inputs_embeds.dtype,
        )

        mmcls_vec = None
        if self.task_type == "cls":
            mmcls_vec = self._build_mmcls_anchor(
                mm_outputs=mm_outputs,
                target_device=inputs_embeds.device,
                target_dtype=inputs_embeds.dtype,
            )

        inputs_embeds, attention_mask, labels, mmcls_positions = self._expand_with_mm_tokens(
            input_ids,
            inputs_embeds,
            attention_mask,
            labels,
            mm_pmn_tokens.mm_tokens,
            pmn_tokens=mm_pmn_tokens.pmn_tokens,
            mmcls_vec=mmcls_vec,
            append_cls_query=True,
        )

        if self.task_type == "cls":
            return self._forward_cls(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                mm_inputs=mm_inputs,
                mmcls_positions=mmcls_positions,
                **kwargs,
            )

        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, mm_inputs=None, **kwargs):
        if past_key_values is not None:
            mm_inputs = None
        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
        }
        if mm_inputs is not None:
            model_inputs["mm_inputs"] = mm_inputs
        model_inputs.update(kwargs)
        return model_inputs

    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        mm_inputs: Optional[Dict[str, torch.Tensor]] = None,
        mm_input_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        base_template = os.environ.get("MM_BASE_TEMPLATE", "").lower()
        min_new_tokens = os.environ.get("MM_MIN_NEW_TOKENS")
        if min_new_tokens and "llama" in base_template:
            try:
                min_new_tokens = int(min_new_tokens)
            except ValueError:
                min_new_tokens = None
            if isinstance(min_new_tokens, int) and min_new_tokens > 0:
                kwargs.setdefault("min_new_tokens", min_new_tokens)
        ban_assistant = os.environ.get("MM_BAN_ASSISTANT")
        if ban_assistant and "llama" in base_template:
            bad_words_ids = kwargs.get("bad_words_ids") or []
            assistant_ids = []
            if self.tokenizer is not None:
                try:
                    assistant_ids = self.tokenizer.encode("assistant", add_special_tokens=False)
                except Exception:
                    assistant_ids = []
            if assistant_ids:
                bad_words_ids = list(bad_words_ids) + [assistant_ids]
                kwargs["bad_words_ids"] = bad_words_ids
        gen_input_ids = mm_input_ids if mm_input_ids is not None else input_ids
        if gen_input_ids is None or (torch.is_tensor(gen_input_ids) and gen_input_ids.numel() == 0):
            return self.language_model.generate(
                attention_mask=attention_mask,
                **kwargs,
            )
        if gen_input_ids is None:
            return self.language_model.generate(
                attention_mask=attention_mask,
                **kwargs,
            )
        inputs_embeds = self.language_model.get_input_embeddings()(gen_input_ids)
        mm_outputs = self._encode_mm(mm_inputs, inputs_embeds.device)
        if next(self.mm_projector.parameters()).device != inputs_embeds.device:
            self.mm_projector = self.mm_projector.to(inputs_embeds.device)
        if next(self.pmn_projector.parameters()).device != inputs_embeds.device:
            self.pmn_projector = self.pmn_projector.to(inputs_embeds.device)
        mm_pmn_tokens = prepare_mm_pmn_tokens(
            mm_outputs,
            mm_projector=self.mm_projector,
            pmn_projector=self.pmn_projector,
            enc_time_pos_enc=bool(self.mm_cfg.enc_time_pos_enc),
            target_dtype=inputs_embeds.dtype,
        )
        inputs_embeds, attention_mask, _, _ = self._expand_with_mm_tokens(
            gen_input_ids,
            inputs_embeds,
            attention_mask,
            None,
            mm_pmn_tokens.mm_tokens,
            pmn_tokens=mm_pmn_tokens.pmn_tokens,
            mmcls_vec=None,
            append_cls_query=False,
        )
        if "inputs_embeds" in kwargs:
            kwargs.pop("inputs_embeds")
        return self.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **kwargs,
        )

    def gradient_checkpointing_enable(self, *args, **kwargs):
        if hasattr(self.language_model, "gradient_checkpointing_enable"):
            return self.language_model.gradient_checkpointing_enable(*args, **kwargs)
        return None

    def gradient_checkpointing_disable(self):
        if hasattr(self.language_model, "gradient_checkpointing_disable"):
            return self.language_model.gradient_checkpointing_disable()
        return None

    def enable_input_require_grads(self):
        if hasattr(self.language_model, "enable_input_require_grads"):
            return self.language_model.enable_input_require_grads()
        if hasattr(self.language_model, "get_input_embeddings"):
            emb = self.language_model.get_input_embeddings()
            if emb is not None:
                emb.weight.requires_grad_(True)
        return None

    @property
    def device(self) -> torch.device:
        for p in self.language_model.parameters():
            return p.device
        return torch.device("cpu")


# ---- helper for plugin ----

def build_mmgrats_model_tokenizer(model_dir: str, model_info=None, model_kwargs=None, load_model: bool = True, **kwargs):
    from swift.llm import get_model_tokenizer

    base_model_type = os.environ.get("MM_BASE_MODEL_TYPE", None)
    model, tokenizer = get_model_tokenizer(model_dir, model_type=base_model_type)

    special_token_list = ["<mm>", "<pm>"]
    deduped_special_tokens = []
    for tok in special_token_list:
        if tok not in deduped_special_tokens:
            deduped_special_tokens.append(tok)
    special_tokens = {"additional_special_tokens": deduped_special_tokens}
    tokenizer.add_special_tokens(special_tokens)
    model.resize_token_embeddings(len(tokenizer))

    for tok in deduped_special_tokens:
        tokens = tokenizer.tokenize(tok)
        if tokens != [tok]:
            raise ValueError(f"special token {tok} is not a single token: {tokens}")

    mm_cfg = MMConfig(
        encoder_ckpt=os.environ.get("MM_ENCODER_CKPT", ""),
        enc_output_fn=os.environ.get("MM_ENC_OUTPUT_FN", "query"),
        enc_time_pos_enc=str(os.environ.get("MM_ENC_TIME_POS_ENC", "false")).lower() in {"1", "true", "yes"},
        task_type=os.environ.get("MM_TASK_TYPE", "sft"),
        cls_num_layers=int(os.environ.get("MM_CLS_NUM_LAYERS", "4")),
        cls_hidden_dim=int(os.environ.get("MM_CLS_HIDDEN_DIM", "1024")),
        cls_num_classes=int(os.environ.get("MM_CLS_NUM_CLASSES", "3")),
        cls_time_gap_enc=str(os.environ.get("MM_CLS_TIME_GAP_ENC", "false")).lower() in {"1", "true", "yes"},
        lm_loss_weight=float(os.environ.get("MM_LM_LOSS_WEIGHT", "1.0")),
        cls_loss_weight=float(os.environ.get("MM_CLS_LOSS_WEIGHT", "1.0")),
        compute_cls_loss_fn=os.environ.get("MM_COMPUTE_CLS_LOSS_FN", "ce"),
        use_encoder_cls_token=str(os.environ.get("MM_USE_ENCODER_CLS_TOKEN", "false")).lower() in {"1", "true", "yes"},
        pmn_use_text_memory=str(
            os.environ.get("MM_DPM_USE_TEXT_MEMORY", os.environ.get("MM_PMN_USE_TEXT_MEMORY", "true"))
        ).lower() in {"1", "true", "yes"},
    )

    mm_model = MMgratsModelPMN(model, tokenizer, mm_cfg)
    mm_model.set_special_token_ids(
        mm_token_id=tokenizer.convert_tokens_to_ids("<mm>"),
        pm_token_id=tokenizer.convert_tokens_to_ids("<pm>"),
    )

    return mm_model, tokenizer
