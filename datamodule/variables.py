from __future__ import annotations
from typing import Tuple, List


class ADNIVar:
    # --- basic ---
    missing_annotation: str = "N/A"
    ICV_COL: str = "eTIV-seg"

    # --- metadata (cat + selected continuous) ---
    META_VAR: Tuple[str, ...] = (
        "PTETHCAT",
        "PTGENDER",
        "PTMARRY",
        "PTRACCAT",
        "APOE4",
        "AGE",
        "PTEDUCAT",
    )

    # --- feature groups  ---
    USE_PRETRAINED_VARIABLES: Tuple[str, ...] = (
        "APOE4",
        "AGE",
        "PTEDUCAT",
        "PTETHCAT",
        "PTGENDER",
        "PTMARRY",
        "PTRACCAT",
        "Entorhinal-Seg",
        "Fusiform-Seg",
        "MidTemp-Seg",
        "Hippocampus-Seg",
        "Ventricles-Seg",
        "WholeBrain-Seg",
        "New-Amygdala-Seg",
        "New-Parahippocampal-Seg",
        "New-Precuneus-Seg",
        "New-Superior-Parietal",
        "New-LateralVentricle-Seg",
        "New-FrontalLobe-Seg",
        "New-TemporalLobe-Seg",
        "New-ParietalLobe-Seg",
        "LDELTOTAL",
        "TRABSCOR",
        "FAQ",
        "ADAS13",
        "MMSE",
        "CDRSB",
    )

    USE_PRETRAINED_VARIABLES_NO_MRI: Tuple[str, ...] =(
        "APOE4",
        "AGE",
        "PTEDUCAT",
        "PTETHCAT",
        "PTGENDER",
        "PTMARRY",
        "PTRACCAT",
        "LDELTOTAL",
        "TRABSCOR",
        "FAQ",
        "ADAS13",
        "MMSE",
        "CDRSB",
    )

    # without eTIV / ICV
    MRI_BIOMARKER: Tuple[str, ...] = (
        "Entorhinal-Seg",
        "Fusiform-Seg",
        "MidTemp-Seg",
        "Hippocampus-Seg",
        "Ventricles-Seg",
        "WholeBrain-Seg",
        "New-Amygdala-Seg",
        "New-Parahippocampal-Seg",
        "New-Precuneus-Seg",
        "New-Superior-Parietal",
        "New-LateralVentricle-Seg",
        "New-FrontalLobe-Seg",
        "New-TemporalLobe-Seg",
        "New-ParietalLobe-Seg",
    )

    COGNITIVE_SCALE: Tuple[str, ...] = (
        "LDELTOTAL",
        "TRABSCOR",
        "FAQ",
        "ADAS13",
        "MMSE",
        "CDRSB",
    )

    LIST_LIKE_COLS: Tuple[str, ...] = (
                                          "Label",
                                          "Time",
                                          ICV_COL,
                                      ) + MRI_BIOMARKER + COGNITIVE_SCALE

    CATEGORICAL_FEATURES: Tuple[str, ...] = (
        "PTETHCAT",
        "PTGENDER",
        "PTMARRY",
        "PTRACCAT",
        "APOE4",
    )

    CONTINUOUS_FEATURES: Tuple[str, ...] = (
                                               "AGE",
                                               "PTEDUCAT",
                                           ) + MRI_BIOMARKER + COGNITIVE_SCALE

    @classmethod
    def meta_vars(cls, process_age: str = "default") -> Tuple[str, ...]:
        process_age = str(process_age).lower()
        if process_age == "ts":
            return tuple(v for v in cls.META_VAR if v != "AGE")
        if process_age in {"default", "meta_3rd"}:
            return cls.META_VAR
        raise ValueError(f"Unsupported process_age: {process_age}")

    # --- derived ---
    @classmethod
    def icv_norm_targets(cls) -> Tuple[str, ...]:
        return tuple(x for x in cls.MRI_BIOMARKER if x != cls.ICV_COL)

    @classmethod
    def as_list(cls, x: Tuple[str, ...]) -> List[str]:
        return list(x)
