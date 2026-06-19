from __future__ import annotations

import sys
import os
current_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_path)))
if project_root not in sys.path:
    sys.path.append(project_root)

import json
import random

from pathlib import Path
from typing import Any, Dict, List, Optional

from torch.utils.data import Dataset

from datamodule.TimeSeqBrainTabularDataset import TimeSeqImagingAndTabularDataset
from datamodule.variables import ADNIVar



def _env_or(value: Optional[str], env_key: str) -> Optional[str]:
    return value if value else os.environ.get(env_key)


def _resolve_use_variables(name: Optional[str]):
    if not name:
        return ADNIVar.USE_PRETRAINED_VARIABLES_NO_MRI
    if name == "USE_PRETRAINED_VARIABLES_NO_MRI":
        return ADNIVar.USE_PRETRAINED_VARIABLES_NO_MRI
    if name == "USE_PRETRAINED_VARIABLES":
        return ADNIVar.USE_PRETRAINED_VARIABLES
    return ADNIVar.USE_PRETRAINED_VARIABLES_NO_MRI


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _drop_trailing_assistant(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    if not messages:
        return messages
    trimmed = list(messages)
    while trimmed and trimmed[-1].get("role") == "assistant":
        trimmed.pop()
    return trimmed

def _ensure_messages(sample: Dict[str, Any], drop_assistant: bool = False) -> List[Dict[str, str]]:
    messages = sample.get("messages")
    if not isinstance(messages, list):
        raise ValueError("QA sample must contain a messages list.")
    if drop_assistant:
        return _drop_trailing_assistant(messages)
    return messages


def _assert_mm_split(split: str, qa_jsonl: str, data_image_path: str) -> None:
    split = str(split).strip().lower()
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"split must be one of train/validation/test, got: {split!r}")
    qa_name = Path(str(qa_jsonl)).name.lower()
    if split == "validation" and qa_name.startswith("test_"):
        raise ValueError(f"validation split points to test JSONL: {qa_jsonl}")
    if split == "test" and qa_name.startswith("validation_"):
        raise ValueError(f"test split points to validation JSONL: {qa_jsonl}")
    image_split_dir = Path(str(data_image_path)) / split
    if not image_split_dir.exists():
        raise FileNotFoundError(f"missing image split directory: {image_split_dir}")


def _assert_mm_subject_alignment(qa_names: List[str], mm_index: Dict[str, int], split: str) -> None:
    missing = sorted(set(qa_names) - set(mm_index))
    if missing:
        preview = ", ".join(missing[:5])
        raise KeyError(f"{split} QA subjects missing in multimodal dataset: {preview}")

class MMQADataset(Dataset):
    def __init__(
        self,
        qa_jsonl: str,
        data_image_path: Optional[str] = None,
        data_tabular_path: Optional[str] = None,
        split: str = "train",
        use_variables_name: Optional[str] = None,
        drop_assistant: bool = False,
        img_tab_aug: bool = False,
    ) -> None:
        # qa_jsonl: path to a JSONL file with QA records (name/question/answer/messages).
        # data_image_path/data_tabular_path: paths for imaging and tabular sources used by the MM dataset.
        # split: dataset split string passed into TimeSeqImagingAndTabularDataset ("train"/"validation"/"test").
        # use_variables_name: optional ADNIVar preset name for tabular feature selection.
        self.qa_jsonl = str(qa_jsonl)
        self.split = str(split).strip().lower()
        self.drop_assistant = bool(drop_assistant)
        self.img_tab_aug = bool(img_tab_aug)
        self.qa = _load_jsonl(self.qa_jsonl)

        if not data_image_path or not data_tabular_path:
            raise ValueError("data_image_path and data_tabular_path are required")
        _assert_mm_split(self.split, self.qa_jsonl, str(data_image_path))

        use_variables = _resolve_use_variables(use_variables_name)
        use_augmentation = bool(self.split == "train" and self.img_tab_aug)
        eval_train_augment_rate = 0.5 if use_augmentation else 0.0
        corruption_rate = 0.1 if use_augmentation else 0.0
        img_transform_train = None
        if use_augmentation:
            from datamodule.transform_fn import soft_img_train_transform
            img_transform_train = soft_img_train_transform

        self.mm_ds = TimeSeqImagingAndTabularDataset(
            data_path_image=data_image_path,
            data_path_tabular=data_tabular_path,
            mode=self.split,
            eval_train_augment_rate=eval_train_augment_rate,
            corruption_rate=corruption_rate,
            eval_one_hot=False,
            img_transform_train=img_transform_train,
            use_variables=use_variables,
            process_age="ts"
        )
        self.mm_index = {name: i for i, name in enumerate(self.mm_ds.seq_name)}
        qa_names = [str(item.get("name", "")).strip() for item in self.qa]
        if any(not name for name in qa_names):
            raise ValueError(f"{self.split} QA JSONL contains records without a non-empty name: {self.qa_jsonl}")
        _assert_mm_subject_alignment(qa_names, self.mm_index, self.split)
        # Cache MM items by subject name to avoid repeated disk I/O and preprocessing.
        # self.cache = LRUCache(capacity=cache_size)

    def __len__(self) -> int:
        return len(self.qa)

    def _load_mm_item(self, name: str) -> Dict[str, Any]:
        idx = self.mm_index[name]
        return self.mm_ds[idx]

    def __getitem__(self, index: int) -> Dict[str, Any]:
        # index: integer row id for the QA JSONL list.
        # Returns a dict with:
        # - "messages": list of {"role": ..., "content": ...} dicts ready for chat formatting
        # - "name": subject/sequence identifier string used to fetch MM data
        # - "mm_item": dict from TimeSeqImagingAndTabularDataset (usually tensors + metadata)
        sample = self.qa[index]
        name = sample.get("name")
        messages = _ensure_messages(sample, drop_assistant=self.drop_assistant)
        mm_item = self._load_mm_item(name)

        return {
            "messages": messages,
            "name": name,
            "mm_item": mm_item,
        }

    def select(self, indices: List[int]) -> Dataset:
        if not isinstance(indices, list):
            indices = list(indices)
        return MMSubset(self, indices)

    def shuffle(self, seed: Optional[int] = None, buffer_size: Optional[int] = None) -> "MMSubset":
        """Return a shuffled subset for Swift's dataset loader compatibility."""
        rng = random.Random(seed)
        indices = list(range(len(self)))
        rng.shuffle(indices)
        return MMSubset(self, indices)


def example_dataset_loading() -> None:
    qa_jsonl = _env_or(None, "MM_QA_JSONL")
    data_image = _env_or(None, "MM_DATA_IMAGE_PATH")
    data_tabular = _env_or(None, "MM_DATA_TABULAR_PATH")
    if not qa_jsonl or not data_image or not data_tabular:
        raise ValueError("Set MM_QA_JSONL, MM_DATA_IMAGE_PATH, and MM_DATA_TABULAR_PATH for the smoke test.")
    split = _env_or(None, "MM_DATA_SPLIT") or "train"

    dataset = MMQADataset(
        qa_jsonl=qa_jsonl,
        data_image_path=data_image,
        data_tabular_path=data_tabular,
        split=split,
    )
    sample = dataset[0]
    print("sample keys:", list(sample.keys()))
    print("name:", sample["name"])
    print("num_messages:", len(sample["messages"]))
    print("mm_item keys:", list(sample["mm_item"].keys()))


class MMSubset(Dataset):
    def __init__(self, dataset: Dataset, indices: List[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.dataset[self.indices[index]]

    def select(self, indices: List[int]) -> "MMSubset":
        if not isinstance(indices, list):
            indices = list(indices)
        mapped = [self.indices[i] for i in indices]
        return MMSubset(self.dataset, mapped)

    def shuffle(self, seed: Optional[int] = None, buffer_size: Optional[int] = None) -> "MMSubset":
        """Return a shuffled subset of the current indices."""
        rng = random.Random(seed)
        indices = list(self.indices)
        rng.shuffle(indices)
        return MMSubset(self.dataset, indices)


if __name__ == "__main__":
    example_dataset_loading()
