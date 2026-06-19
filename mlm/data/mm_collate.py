from __future__ import annotations

from typing import Any, Dict, List

import torch


def _collate_mm_items(mm_items: List[Dict[str, Any]]) -> Any:
    """Collate a list of multimodal item dicts into stacked tensors when possible."""
    if len(mm_items) == 0:
        return mm_items
    if not isinstance(mm_items[0], dict):
        return mm_items
    keys = mm_items[0].keys()
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [m[k] for m in mm_items]
        if all(torch.is_tensor(v) for v in vals):
            shapes = [v.shape for v in vals]
            if all(s == shapes[0] for s in shapes):
                out[k] = torch.stack(vals, dim=0)
            elif all(len(s) >= 1 and s[1:] == shapes[0][1:] for s in shapes):
                details = ", ".join(f"idx={i}:shape={tuple(s)}" for i, s in enumerate(shapes))
                raise ValueError(
                    f"mm_collate found mismatched leading dim for key='{k}'. "
                    f"All temporal dimensions must already be aligned. {details}"
                )
            else:
                out[k] = vals
        else:
            out[k] = vals
    return out


def mm_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract messages/names/mm_item from batch and collate mm_item fields."""
    messages = [b["messages"] for b in batch]
    names = [b.get("name", "") for b in batch]
    mm_items = [b["mm_item"] for b in batch]

    mm_batch = _collate_mm_items(mm_items)

    return {
        "messages": messages,
        "name": names,
        "mm_item": mm_batch,
    }
