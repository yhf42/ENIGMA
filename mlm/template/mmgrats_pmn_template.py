from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from mlm.data.mm_collate import _collate_mm_items, mm_collate
from swift.llm import Template

"""
mm token injector placeholder (PMN variant)
"""
_R_FLAGS = ("R1", "R2", "R3", "R4")
_JSON_OUT_FLAG = "json_out"
_DX_FLAG = "DX"


def _parse_instruction_pattern(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        tokens = [str(v).strip() for v in value]
    else:
        text = str(value).strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        tokens = [t.strip().strip("'\"") for t in text.split(",") if t.strip()]
    out: List[str] = []
    for token in tokens:
        if not token:
            continue
        if token.lower() == _JSON_OUT_FLAG:
            out.append(_JSON_OUT_FLAG)
            continue
        upper = token.upper()
        if upper in _R_FLAGS or upper == _DX_FLAG:
            out.append(upper)
    return out


def _load_instruction_task(path_value: Optional[str]) -> Dict[str, Any]:
    if not path_value:
        return {}
    path = Path(str(path_value))
    if not path.is_absolute():
        path = (Path(os.getcwd()) / path).resolve()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _apply_prepare_masking(pattern: List[str], apply_fn: Optional[str]) -> List[str]:
    if not pattern:
        return []
    mode = (apply_fn or "").strip().lower()
    if mode != "rand_add":
        return pattern
    r_flags = [p for p in pattern if p in _R_FLAGS]
    if not r_flags:
        return pattern
    total = 1 << len(r_flags)
    choice = random.SystemRandom().randrange(total)
    selected = {flag for i, flag in enumerate(r_flags) if choice & (1 << i)}
    out: List[str] = []
    for token in pattern:
        if token in _R_FLAGS:
            if token in selected:
                out.append(token)
        else:
            out.append(token)
    return out


def _build_instruction_parts(pattern: List[str], instruction_task: Dict[str, Any]) -> tuple[str, str]:
    """Return (r_instruction, json_instruction) to allow ordering control."""
    if not pattern:
        return "", ""
    instr_map = instruction_task.get("instruction") or {}
    r_text = ""
    json_text = ""
    if _JSON_OUT_FLAG in pattern:
        json_text = "Please respond in strict JSON format only."
    task_flags = [p for p in pattern if p in _R_FLAGS or p == _DX_FLAG]
    if task_flags:
        head = "These records include longitudinal cognitive and MRI assessments available up to the current visit. Using the available evidence, complete the following assessment components:"
        lines = [instr_map.get(flag, "") for flag in task_flags if instr_map.get(flag, "")]
        if lines:
            r_text = head + "\n" + "\n".join(lines)
        else:
            r_text = head
    return r_text.strip(), json_text.strip()


def _resolve_instruction_context() -> Tuple[tuple[str, str], List[str], Dict[str, Any]]:
    raw_pattern = _parse_instruction_pattern(os.environ.get("MM_INSTRUCTION_PATTERN"))
    if not raw_pattern:
        return ("", ""), [], {}
    instruction_path = os.environ.get("MM_INSTRUCTION_PATH")
    instruction_task = _load_instruction_task(instruction_path)
    apply_fn = os.environ.get("MM_APPLY_PREPARE_FN", "determine_add")
    run_mode = os.environ.get("MM_RUN_MODE", "").strip().lower()
    if apply_fn == "rand_add" and run_mode in {"infer", "test"}:
        apply_fn = "determine_add"
    pattern = _apply_prepare_masking(raw_pattern, apply_fn)
    instruction = _build_instruction_parts(pattern, instruction_task)
    return instruction, pattern, instruction_task


def _filter_gt_response(
    messages: List[Dict[str, str]],
    pattern: List[str],
    instruction_task: Dict[str, Any],
    strict_json: bool = False,
) -> List[Dict[str, str]]:
    if not messages or not pattern:
        return messages
    response_map = instruction_task.get("response") or {}
    if any(flag in _R_FLAGS for flag in pattern) and not response_map:
        raise ValueError("instruction_task.response is required when instruction_pattern contains R-flags.")
    idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant":
            idx = i
            break
    if idx is None:
        return messages
    content = messages[idx].get("content", "")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as e:
        if strict_json:
            raise ValueError("assistant content must be JSON when instruction_pattern includes json_out.") from e
        return messages
    if not isinstance(payload, dict):
        if strict_json:
            raise ValueError(
                "assistant content must be a JSON object when instruction_pattern includes json_out."
            )
        return messages

    ordered_keys: List[str] = []
    for flag in pattern:
        if flag in _R_FLAGS:
            key = response_map.get(flag)
            if not key:
                raise ValueError(f"Missing response mapping for {flag} in instruction_task.response")
            ordered_keys.append(key)
    if _DX_FLAG in pattern:
        ordered_keys.append("predicted_dx_visit_4")
    if not ordered_keys:
        if strict_json:
            updated = list(messages)
            updated[idx] = {**updated[idx], "content": json.dumps(payload, ensure_ascii=False)}
            return updated
        return messages

    unique_keys: List[str] = []
    for key in ordered_keys:
        if key not in unique_keys:
            unique_keys.append(key)

    filtered: Dict[str, Any] = {}
    for key in unique_keys:
        if key not in payload:
            raise ValueError(f"assistant JSON missing expected key: {key}")
        filtered[key] = payload[key]

    if _JSON_OUT_FLAG in pattern:
        updated_content = json.dumps(filtered, ensure_ascii=False)
    else:
        text_parts: List[str] = []
        for key in unique_keys:
            value = filtered.get(key)
            text = value if isinstance(value, str) else str(value)
            text = text.strip()
            if text:
                text_parts.append(text)
        if not text_parts:
            raise ValueError("No non-empty text found after applying instruction_pattern.")
        updated_content = "\n".join(text_parts)

    updated = list(messages)
    updated[idx] = {**updated[idx], "content": updated_content}
    return updated


def filter_gt_messages(messages: List[Dict[str, str]], name: Optional[str] = None) -> List[Dict[str, str]]:
    _, pattern, instruction_task = _resolve_instruction_context()
    run_mode = os.environ.get("MM_RUN_MODE", "").strip().lower()
    if not pattern or run_mode not in {"infer", "validation", "test"}:
        return messages
    return _filter_gt_response(messages, pattern, instruction_task, strict_json=(_JSON_OUT_FLAG in pattern))


def _should_left_pad_for_current_mode() -> bool:
    # all mode corresponds to left-pad
    run_mode = os.environ.get("MM_RUN_MODE", "").strip().lower()
    return run_mode in {"train","infer", "test", "validation"}


def _inject_placeholders(messages: List[Dict[str, str]], instruction: Optional[tuple[str, str]] = None) -> List[Dict[str, str]]:
    if not messages:
        return messages
    out = []
    injected = False
    for msg in messages:  # format placeholder here
        if msg.get("role") == "user" and not injected:
            content = msg.get("content", "")
            prefix = ""
            if "<mm>" not in content:
                prefix = "The image-tabular longitudinal records of given subject are encoded as <mm>. "
            if "<pm>" not in content:
                prefix += "The related population clusters could represent as <pm>. "
            if instruction is None:
                instruction, _, _ = _resolve_instruction_context()
            r_text, json_text = instruction
            # Order: prefix + R-instructions + question + JSON instruction
            if r_text:
                content = f"{prefix}{r_text} {content}".strip()
            else:
                content = f"{prefix}{content}".strip()
            if json_text:
                content = f"{content} {json_text}".strip()
            out.append({"role": msg.get("role", "user"), "content": content})
            injected = True
        else:
            out.append(msg)
    return out


class MMGraTSPMNTemplate(Template):
    def __init__(
        self,
        processor,
        template_meta,
        default_system: str | None = None,
        max_length: int | None = None,
        **kwargs,
    ):
        """Initialize template with processor metadata and optional max length."""
        super().__init__(
            processor=processor,
            template_meta=template_meta,
            default_system=default_system,
            max_length=max_length,
            **kwargs,
        )
        self.max_length = max_length
        self.placeholder_tokens = ["<mm>", "<pm>"]
        self._sync_padding_side()

    def _sync_padding_side(self) -> str:
        tokenizer = self.processor
        target = "left" if _should_left_pad_for_current_mode() else "right"
        if tokenizer is not None and getattr(tokenizer, "padding_side", None) != target:
            tokenizer.padding_side = target
        return target

    def _encode_impl(self, messages: List[Dict[str, str]], name: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """Tokenize chat messages, build labels/attention mask, and apply max length."""
        # step1: instruction injection
        instruction, pattern, instruction_task = _resolve_instruction_context()
        run_mode = os.environ.get("MM_RUN_MODE", "").strip().lower()
        if pattern and run_mode in {"train", "validation", "test"}:
            messages = _filter_gt_response(
                messages,
                pattern,
                instruction_task,
                strict_json=(_JSON_OUT_FLAG in pattern),
            )
        messages = _inject_placeholders(messages, instruction=instruction)
        tokenizer = self.processor
        if tokenizer is None:
            raise ValueError("processor/tokenizer is required")
        # step2: compute text tokens for full message(QA-pair)
        add_gen_prompt = not (messages and messages[-1].get("role") == "assistant")
        full = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_gen_prompt,
            return_tensors="pt",
        )[0]
        # step3: compute labels from Answer (role=assistant) and mark
        if messages and messages[-1].get("role") == "assistant":
            prompt = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )[0]
            labels = full.clone()
            prompt_len = self._resolve_prompt_length(full, prompt, tokenizer)
            labels[:prompt_len] = -100  # ignore_index=-100 in CrossEntropyLoss
        else:
            labels = torch.full_like(full, -100)

        # step 4: attn mask for text token seqs
        attention_mask = torch.ones_like(full)

        if self.max_length is not None and full.shape[0] > self.max_length:
            full = full[: self.max_length]
            labels = labels[: self.max_length]
            attention_mask = attention_mask[: self.max_length]

        return {
            "input_ids": full,
            "labels": labels,
            "attention_mask": attention_mask,
        }

    @staticmethod
    def _resolve_prompt_length(full: torch.Tensor, prompt: torch.Tensor, tokenizer) -> int:
        """Resolve prompt length with a minimal BOS alignment fallback."""
        full_len = int(full.shape[0])
        prompt_len = int(prompt.shape[0])
        if prompt_len == 0:
            return 0
        if full_len >= prompt_len and torch.equal(full[:prompt_len], prompt):
            return prompt_len

        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is not None:
            if full_len >= prompt_len + 1 and int(full[0].item()) == bos_id:
                if torch.equal(full[1 : 1 + prompt_len], prompt):
                    return prompt_len + 1
            if prompt_len > 1 and int(prompt[0].item()) == bos_id:
                if full_len >= prompt_len - 1 and torch.equal(full[: prompt_len - 1], prompt[1:]):
                    return prompt_len - 1

        # Fallback: longest common prefix length to avoid label shift.
        max_len = min(full_len, prompt_len)
        lcp = 0
        for i in range(max_len):
            if int(full[i].item()) != int(prompt[i].item()):
                break
            lcp += 1
        if os.environ.get("MM_DEBUG_LABELS") == "1":
            print(f"[mmgrats_pmn_template] prompt mismatch: full={full_len} prompt={prompt_len} lcp={lcp}")
        return lcp

    def _infer_filt_special_token(self, text: str) -> str:
        """Filter special tokens in inference outputs based on MM_BASE_MODEL_TYPE.
        Extend for new models by adding a new branch keyed by MM_BASE_MODEL_TYPE,
        keeping the logic inference-only to avoid affecting training/labeling.
        """
        base_model_type = os.environ.get("MM_BASE_MODEL_TYPE", "").strip().lower()
        if not base_model_type:
            return text

        if "llama" in base_model_type:
            # Llama: remove header blocks and any leading assistant prefix.
            if text.startswith("<|begin_of_text|>"):
                text = text[len("<|begin_of_text|>"):]
            while text.startswith("<|start_header_id|>"):
                end_idx = text.find("<|end_header_id|>")
                if end_idx == -1:
                    break
                text = text[end_idx + len("<|end_header_id|>"):]
                text = text.lstrip("\n")
            for token in ("<|eot_id|>", "<|end_of_text|>"):
                if token in text:
                    text = text.split(token, 1)[0]
            stripped = text.lstrip()
            lower = stripped.lower()
            if lower.startswith("assistant"):
                next_char = stripped[len("assistant") : len("assistant") + 1]
                if next_char == "" or next_char.isspace() or next_char in ":>#-":
                    stripped = stripped[len("assistant"):]
                    stripped = stripped.lstrip(" \t\r\n:>#-")
            return self._strip_thinking_blocks(stripped)

        if "qwen" in base_model_type:
            # Qwen: skip_special_tokens removes common special tokens.
            # Keep output format aligned to dataset by stripping thinking blocks.
            if "<|im_end|>" in text:
                text = text.split("<|im_end|>", 1)[0]
            return self._strip_thinking_blocks(text)

        raise ValueError(
            f"Unsupported MM_BASE_MODEL_TYPE for infer token filtering: {base_model_type!r}. "
            "Only 'qwen*' and 'llama*' are currently supported."
        )

    @staticmethod
    def _strip_thinking_blocks(text: str) -> str:
        if not text:
            return text
        # Remove complete <think>...</think> blocks (multiline).
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
        # Handle truncated generation with dangling think tags.
        cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def decode(self, generate_ids, *, is_finished: bool = True, first_token: bool = True, **kwargs) -> Any:
        """Decode generation output; filter special tokens only during inference."""
        if self.mode == "pt":
            kwargs.setdefault("skip_special_tokens", True)
        text = super().decode(generate_ids, is_finished=is_finished, first_token=first_token, **kwargs)
        if self.mode == "pt":
            text = self._infer_filt_special_token(text)
        return text

    def _pad_batch(self, items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Pad input_ids/labels/attention_mask to the max sequence length in the batch."""
        padding_side = self._sync_padding_side()
        use_left_padding = padding_side == "left"
        max_len = max(x["input_ids"].shape[0] for x in items)
        pad_id = self.processor.pad_token_id
        if pad_id is None:
            pad_id = 0
        input_ids = torch.full((len(items), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(items), max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(items), max_len), dtype=torch.long)

        for i, item in enumerate(items):
            cur_len = item["input_ids"].shape[0]
            if use_left_padding:
                start = max_len - cur_len
                end = max_len
            else:
                start = 0
                end = cur_len
            input_ids[i, start:end] = item["input_ids"]
            labels[i, start:end] = item["labels"]
            attention_mask[i, start:end] = item["attention_mask"]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

    def data_collator(self, features: List[Dict[str, Any]], padding_to: int | None = None, **kwargs) -> Dict[str, Any]:
        """Collate dataset features into a batch with padded text fields and mm_inputs."""
        if not features:
            return {}
        if "input_ids" in features[0]:
            encoded_items = []
            for feat in features:
                input_ids = feat["input_ids"]
                if not torch.is_tensor(input_ids):
                    input_ids = torch.tensor(input_ids, dtype=torch.long)
                labels = feat.get("labels")
                if labels is None:
                    labels = torch.full_like(input_ids, -100)
                elif not torch.is_tensor(labels):
                    labels = torch.tensor(labels, dtype=torch.long)
                attention_mask = feat.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids)
                elif not torch.is_tensor(attention_mask):
                    attention_mask = torch.tensor(attention_mask, dtype=torch.long)
                encoded_items.append(
                    {
                        "input_ids": input_ids,
                        "labels": labels,
                        "attention_mask": attention_mask,
                    }
                )
            padded = self._pad_batch(encoded_items)
            mm_items = [f.get("mm_item") for f in features]
            padded["mm_inputs"] = _collate_mm_items(mm_items)
            return padded

        batch = mm_collate(features)
        messages_list = batch["messages"]
        names_list = batch.get("name") or []

        encoded = [
            self._encode_impl(msgs, name=names_list[i] if i < len(names_list) else None)
            for i, msgs in enumerate(messages_list)
        ]
        padded = self._pad_batch(encoded)

        padded["mm_inputs"] = batch["mm_item"]
        return padded

    # keep compatibility with Template API
    def _data_collator(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compatibility wrapper for the Template API data collator."""
        return self.data_collator(features)

    def encode(self, inputs, return_length: bool = False, return_template_inputs: bool = False, **kwargs):
        """Encode messages (and optional mm_item) into model-ready tensors."""
        messages = inputs
        mm_item = None
        name = None
        template_inputs = None
        if isinstance(inputs, dict):
            messages = inputs.get("messages")
            mm_item = inputs.get("mm_item")
            name = inputs.get("name")
            if return_template_inputs:
                from swift.llm.template.template_inputs import TemplateInputs
                template_inputs = TemplateInputs.from_dict(inputs)
        else:
            if return_template_inputs:
                from swift.llm.template.template_inputs import TemplateInputs
                template_inputs = TemplateInputs.from_dict({"messages": messages})
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        encoded = self._encode_impl(messages, name=name)
        if return_length:
            encoded["length"] = encoded["input_ids"].shape[0]
        if mm_item is not None:
            encoded["mm_item"] = mm_item
        if name is not None:
            encoded["name"] = name
        if return_template_inputs and template_inputs is not None:
            encoded["template_inputs"] = template_inputs
        return encoded

    def _encode(self, inputs, **kwargs):
        """Compatibility wrapper for the Template API encode method."""
        return self.encode(inputs, **kwargs)

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Adjust inputs for multimodal generation to avoid prompt stripping."""
        if self.mode == "pt" and "mm_inputs" in inputs and "input_ids" in inputs and "mm_input_ids" not in inputs:
            input_ids = inputs["input_ids"]
            if torch.is_tensor(input_ids) and input_ids.numel() > 0:
                inputs["mm_input_ids"] = input_ids
                inputs["input_ids"] = input_ids[:, :0]
        return inputs
