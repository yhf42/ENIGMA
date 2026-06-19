from __future__ import annotations

import os
from typing import Any, List

from mlm.data.mm_dataset import MMQADataset
from mlm.modeling.mmgrats_pmn_model import build_mmgrats_model_tokenizer
from mlm.template.mmgrats_pmn_template import MMGraTSPMNTemplate

from swift.llm import (
    DatasetMeta,
    ModelMeta,
    ModelGroup,
    Model,
    TemplateMeta,
    MultiModelKeys,
    register_dataset,
    register_model,
    register_model_arch,
    register_template,
)


def _resolve_split(subsets: List[str]) -> str:
    if not subsets:
        raise ValueError("mmgrats_qa split is required, expected one of: train/validation/test")
    if len(subsets) != 1:
        raise ValueError(f"mmgrats_qa expects exactly one subset token, got: {subsets}")
    split = str(subsets[0]).strip().lower()
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported dataset subset token: {subsets[0]}")
    return split


def _pick_dataset_path(split: str) -> str:
    env_map = {
        "train": os.environ.get("MM_QA_TRAIN"),
        "validation": os.environ.get("MM_QA_VAL"),
        "test": os.environ.get("MM_QA_TEST"),
    }
    path = env_map.get(split)
    if not path:
        raise ValueError(f"Missing required dataset env for split={split}")
    if not os.path.isfile(path):
        raise ValueError(f"Dataset file does not exist for split={split}: {path}")
    name = os.path.basename(path).lower()
    if split == "validation" and name.startswith("test_"):
        raise ValueError(f"validation split points to test JSONL: {path}")
    if split == "test" and name.startswith("validation_"):
        raise ValueError(f"test split points to validation JSONL: {path}")
    return path


def _resolve_drop_assistant(split: str) -> bool:
    # drop assistant response for validation and test
    task_type = str(os.environ.get("MM_TASK_TYPE", "sft")).strip().lower()
    eval_two_stage = str(os.environ.get("MM_EVAL_TWO_STAGE", "true")).strip().lower() in {"1", "true", "yes"}
    if split == "train":
        return False
    if split == "validation":
        if task_type == "cls" and not eval_two_stage:
            # one-stage cls validation uses no assistant answer in input.
            return True
        return True
    if split == "test":
        # test script builds its own dataloader; keep plugin behavior inference-style by default.
        return True
    raise ValueError(f"Unsupported split for drop_assistant: {split}")


def _env_bool(key: str, default: bool = False) -> bool:
    value = os.environ.get(key)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _build_mm_dataset(dataset_syntax, dataset_meta, **kwargs: Any):
    raw_subsets = dataset_syntax.subsets or []
    subsets = [str(s) for s in raw_subsets]
    split = _resolve_split(subsets)
    qa_path = _pick_dataset_path(split)
    data_image_path = os.environ.get("MM_DATA_IMAGE_PATH")
    data_tabular_path = os.environ.get("MM_DATA_TABULAR_PATH")
    use_variables_name = os.environ.get("MM_USE_VARIABLES_NAME")
    img_tab_aug = _env_bool("MM_TRAIN_IMG_TAB_AUG", default=False)
    drop_assistant = _resolve_drop_assistant(split)
    print(
        f"[mmgrats_plugin_cls] split={split} qa_path={qa_path} "
        f"drop_assistant={drop_assistant} img_tab_aug={img_tab_aug}"
    )
    return MMQADataset(
        qa_jsonl=qa_path,
        data_image_path=data_image_path,
        data_tabular_path=data_tabular_path,
        split=split,
        use_variables_name=use_variables_name,
        drop_assistant=drop_assistant,
        img_tab_aug=img_tab_aug,
    )


register_model_arch(
    MultiModelKeys(
        arch_name="mmgrats_pmn_cls",
        language_model="language_model",
        vision_tower="mm_encoder",
        aligner="mm_projector",
    ),
    exist_ok=True,
)

register_template(
    TemplateMeta(
        template_type="mmgrats_pmn_cls",
        prefix=[""],
        prompt=[""],
        chat_sep=None,
        suffix=[""],
        template_cls=MMGraTSPMNTemplate,
    ),
    exist_ok=True,
)

register_dataset(
    DatasetMeta(
        dataset_name="mmgrats_qa",
        ms_dataset_id="mmgrats_qa",
        split=["train", "validation", "test"],
        load_function=_build_mm_dataset,
    ),
    exist_ok=True,
)

register_model(
    ModelMeta(
        model_type="mmgrats_qwen_pmn_cls",
        model_groups=[ModelGroup(models=[Model()])],
        template="mmgrats_pmn_cls",
        get_function=build_mmgrats_model_tokenizer,
        model_arch="mmgrats_pmn_cls",
        is_multimodal=True,
    ),
    exist_ok=True,
)
