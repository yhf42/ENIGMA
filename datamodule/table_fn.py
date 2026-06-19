from ast import literal_eval
from collections import OrderedDict
from typing import List, Optional, Sequence, Dict, Any
import numpy as np
import pandas as pd
import os
from datamodule.variables import ADNIVar


def mark_missing(data_df: pd.DataFrame, missing_annotation: str = "N/A"):
    """
    Mark missing values in a (flattened) x_tabular dataframe.

    Parameters
    ----------
    data_df : pd.DataFrame
        DataFrame containing only x_tabular features (continuous + categorical),
        one row per (sample, timepoint).
    missing_annotation : str, default "N/A"
        Annotation used in the raw table to denote missing entries.

    Returns
    -------
    data_with_nan : pd.DataFrame
        Same shape as input, where missing entries (missing_annotation or NaN)
        are unified to NaN. Actual 0-filling is done later.
    missing_mask : np.ndarray of bool, shape (n_samples, n_features)
        Boolean mask where True means that position was missing in the original table.
    """
    df = data_df.copy()

    # unify the annotation "N/A" (or other string) to np.nan
    df = df.mask(df.eq(missing_annotation), np.nan).infer_objects(copy=False)
    # True where original value is missing
    missing_mask = df.isna().to_numpy()

    return df, missing_mask


def _apply_age_processing(
    flat_df: pd.DataFrame,
    names: List[Any],
    times: List[Any],
    time_indices: List[int],
    process_age: str,
) -> pd.DataFrame:
    process_age = str(process_age).lower()
    if process_age == "default":
        return flat_df
    if "AGE" not in flat_df.columns:
        return flat_df
    if process_age not in {"meta_3rd", "ts"}:
        raise ValueError(f"Unsupported process_age: {process_age}")

    age_series = pd.to_numeric(flat_df["AGE"], errors="coerce")
    time_series = pd.to_numeric(pd.Series(times), errors="coerce")

    if process_age == "ts":
        flat_df["AGE"] = age_series + time_series
        return flat_df

    age_meta_by_name: Dict[Any, float] = {}
    for name, age_val, time_val, t_idx in zip(names, age_series, time_series, time_indices):
        if t_idx == 2 and name not in age_meta_by_name:
            if pd.isna(age_val) or pd.isna(time_val):
                continue
            age_meta_by_name[name] = age_val + time_val

    if not age_meta_by_name:
        return flat_df
    flat_df["AGE"] = [
        age_meta_by_name.get(name, age_val)
        for name, age_val in zip(names, age_series)
    ]
    return flat_df


def _normalize_by_icv(row: Dict[str, Any], target_cols: List[str], icv_key: str = "ICV") -> Dict[str, Any]:
    """
    Divide target columns by ICV for the same timepoint, leaving other
    columns untouched. Missing/zero ICV keeps targets as NaN so downstream
    handling can mark them missing.
    """
    icv_val = row.get(icv_key, None)
    if icv_val is None or isinstance(icv_val, str):
        return row

    try:
        icv_num = float(icv_val)
    except (TypeError, ValueError):
        return row

    if icv_num == 0 or np.isnan(icv_num):
        for c in target_cols:
            if c in row:
                row[c] = np.nan
        return row

    for c in target_cols:
        if c in row:
            try:
                row[c] = float(row[c]) / icv_num
            except (TypeError, ValueError):
                row[c] = np.nan
    return row


"""
Tabular data for singular time point
"""


def parse_each_time_tabular(
        data_path_tabular: str,
        mode: str,
        use_variables: Optional[Sequence[str]] = None,
        process_age: str = "default",
):
    """
    Output order is always categorical -> continuous.
    Default feature SET comes from ADNIVar.USE_PRETRAINED_VARIABLES.
    ICV is always kept internally for normalization but may be removed from output.

    Output keys remain the same as before.
    """

    # -------------------- 0) Config from ADNIVar --------------------
    CATEGORICAL_FEATURES = list(ADNIVar.CATEGORICAL_FEATURES)
    CONTINUOUS_FEATURES = list(ADNIVar.CONTINUOUS_FEATURES)

    icv_key = ADNIVar.ICV_COL
    icv_norm_targets = list(ADNIVar.icv_norm_targets())
    missing_annotation = ADNIVar.missing_annotation

    cat_set = set(CATEGORICAL_FEATURES)
    cont_set = set(CONTINUOUS_FEATURES)

    # -------------------- 1) Default SET from USE_PRETRAINED_VARIABLES --------------------
    if use_variables is None:
        use_variables = ADNIVar.USE_PRETRAINED_VARIABLES

    allowed = set(use_variables)

    # -------------------- 2) Output ORDER fixed: cat -> cont --------------------
    ordered_features = [c for c in CATEGORICAL_FEATURES if c in allowed] + \
                       [c for c in CONTINUOUS_FEATURES if c in allowed]

    # -------------------- 3) Internal features: keep ICV (preserve order, no set()) --------------------
    internal_features = ordered_features[:]  # keep output order
    if icv_key not in internal_features:
        internal_features.append(icv_key)

    # -------------------- 4) Load and filter --------------------
    df_seq = pd.read_excel(data_path_tabular)
    df_seq = df_seq[df_seq["Type"] == mode].reset_index(drop=True)

    # -------------------- 5) Parse list-like columns --------------------
    list_like_cols = list(ADNIVar.LIST_LIKE_COLS)
    for col in list_like_cols:
        if col in df_seq.columns:
            df_seq[col] = df_seq[col].apply(lambda x: literal_eval(x) if isinstance(x, str) else x)

    # keep only existing internal features
    internal_features = [c for c in internal_features if c in df_seq.columns]

    # -------------------- 6) Flatten --------------------
    name_seq = df_seq["Name"].tolist()
    time_seq = df_seq["Time"].tolist()
    label_seq = df_seq["Label"].tolist()
    feature_rows = df_seq[internal_features].to_dict(orient="records")

    flat_rows: List[Dict[str, Any]] = []
    flat_names, flat_times, flat_labels, flat_time_indices = [], [], [], []

    for name_i, t_list, lbl, feat_row in zip(name_seq, time_seq, label_seq, feature_rows):
        if not isinstance(t_list, list):
            continue

        label_list = lbl if isinstance(lbl, list) else None

        for t_idx, t_value in enumerate(t_list):
            row_vals = {}
            for col, val in feat_row.items():
                if isinstance(val, list):
                    row_vals[col] = val[t_idx] if t_idx < len(val) else np.nan
                else:
                    row_vals[col] = val

            flat_rows.append(row_vals)
            flat_names.append(name_i)
            flat_times.append(t_value)
            flat_time_indices.append(t_idx)

            if isinstance(label_list, list) and t_idx < len(label_list):
                flat_labels.append(label_list[t_idx])
            else:
                flat_labels.append(np.nan)

    flat_df = pd.DataFrame(flat_rows)

    # -------------------- 7) AGE processing + ICV normalization--------------------
    flat_df = _apply_age_processing(flat_df, flat_names, flat_times, flat_time_indices, process_age)
    if icv_key in flat_df.columns:
        icv = pd.to_numeric(flat_df[icv_key], errors="coerce")
        valid = icv.notna() & (icv != 0)

        for c in icv_norm_targets:  # norm selected variables (MRI_biomarkers - "eTIV")
            if c in flat_df.columns:
                x = pd.to_numeric(flat_df[c], errors="coerce")
                x = x.where(valid, np.nan)  # invalid icv -> nan
                flat_df[c] = x / icv.where(valid)  # valid -> divide

    # -------------------- 8) Restrict to output features (existing only) --------------------
    ordered_features_existing = [c for c in ordered_features if c in flat_df.columns]
    flat_df = flat_df[ordered_features_existing]

    # -------------------- 9) Missing -> NaN + mask --------------------
    flat_with_nan, missing_mask = mark_missing(flat_df, missing_annotation)
    flat_processed = flat_with_nan.copy()

    # -------------------- 10) Continuous z-score --------------------
    for col in ordered_features_existing:
        if col in cont_set:
            s = pd.to_numeric(flat_with_nan[col], errors="coerce")
            mean = s.mean(skipna=True)
            std = s.std(skipna=True)

            if std is None or std == 0 or np.isnan(std):
                flat_processed[col] = (s * 0.0).fillna(0.0)
            else:
                flat_processed[col] = ((s - mean) / std).fillna(0.0)

    # -------------------- 11) Categorical encoding (0 missing, 1..K) --------------------
    for col in ordered_features_existing:
        if col in cat_set:
            series = flat_with_nan[col]
            codes = series.astype("category").cat.codes
            codes = codes + 1
            codes = codes.mask(series.isna(), 0)
            flat_processed[col] = codes.astype(np.int64)

    # -------------------- 12) field_lengths --------------------
    field_lengths = []
    for col in ordered_features_existing:
        if col in cont_set:
            field_lengths.append(1)
        else:
            maxv = flat_processed[col].max() if len(flat_processed) else 0
            if pd.isna(maxv):
                maxv = 0
            field_lengths.append(int(maxv) + 1)

    field_lengths = np.array(field_lengths, dtype=np.int64)

    tabular_array = flat_processed[ordered_features_existing].to_numpy(dtype=np.float32)
    missing_mask = missing_mask.astype(bool)

    return {
        "x_tabular": tabular_array,
        "field_lengths": field_lengths,
        "missing_mask": missing_mask,
        "feature_names": ordered_features_existing,
        "time": flat_times,
        "label": flat_labels,
        "name": flat_names,
        "time_index": flat_time_indices,
    }


"""
Tabular data for time sequence
"""


def parse_temporal_tabular(
    data_path_tabular: str,
    mode: str,
    use_variables: List[str] = None,
    process_age: str = "default",
):
    """
    Temporal version.

    Reuse the numeric processing from parse_each_time_tabular, then group
    per-timepoint rows into sequences by (name, time).

    Key property:
      - For each (name_i, time_i), the x_tabular vector is exactly the same row
        as in parse_each_time_tabular()["x_tabular"] (no extra z-score/encoding).

    Returns
    -------
    dict with:
      {
        # sequence-level tensors (list length = #sequences, each shape = (T_i, D))
        "seq_tabular": List[np.ndarray],       # [(T_i, D), ...]
        "seq_missing_mask": List[np.ndarray],  # [(T_i, D), ...]
        "seq_time": List[List[Any]],
        "seq_label": List[List[Any]],
        "seq_name": List[Any],                # one name per sequence

        # shared feature info
        "field_lengths": np.ndarray,          # (D,)
        "feature_names": List[str],           # length D

        # also return the flattened view (for alignment/debugging)
        "x_tabular": np.ndarray,                # (N_flat, D)
        "missing_mask": np.ndarray,           # (N_flat, D)
        "time": List[Any],                    # length N_flat
        "label": List[Any],                   # length N_flat
        "name": List[Any]                     # length N_flat
        "time_index": List[int],        # length N_flat
      }
    """

    # 1) Use the flat version to do all numeric processing
    flat = parse_each_time_tabular(
        data_path_tabular,
        mode,
        use_variables=use_variables,
        process_age=process_age,
    )

    tabular = flat["x_tabular"]  # (N_flat, D)
    missing_mask = flat["missing_mask"]
    field_lengths = flat["field_lengths"]
    feature_names = flat["feature_names"]
    times = flat["time"]
    labels = flat["label"]
    names = flat["name"]
    time_indices = flat["time_index"]
    N_flat = tabular.shape[0]

    # 2) Group by name, then sort within each group by time to form sequences
    #    OrderedDict keeps subjects in first-appearance order
    index_by_name = OrderedDict()
    for idx in range(N_flat):
        n = names[idx]
        index_by_name.setdefault(n, []).append(idx)

    seq_tabular = []
    seq_missing_mask = []
    seq_time = []
    seq_label = []
    seq_name = []

    for n, idx_list in index_by_name.items():
        # Sort timepoints for this subject by time (assuming times are comparable)
        idx_sorted = sorted(idx_list, key=lambda i: times[i])

        seq_tabular.append(tabular[idx_sorted])  # (T_i, D)
        seq_missing_mask.append(missing_mask[idx_sorted])  # (T_i, D)
        seq_time.append([times[i] for i in idx_sorted])  # [T_i]
        seq_label.append([labels[i] for i in idx_sorted])  # [T_i] or repeated label
        seq_name.append(n)

    return {
        "seq_tabular": seq_tabular,
        "seq_missing_mask": seq_missing_mask,
        "seq_time": seq_time,
        "seq_label": seq_label,
        "seq_name": seq_name,
        "field_lengths": field_lengths,
        "feature_names": feature_names,

        # flattened view, aligned with pretraining
        "x_tabular": tabular,
        "missing_mask": missing_mask,
        "time": times,
        "label": labels,
        "name": names,
        "time_index": time_indices,
    }


if __name__ == "__main__":
    # Simple self-test interface (modify the path locally)
    tabular_path = "/xxx/ADNI_convert_seq/combine_clip_addSeg.xlsx"
    mode = "train"
    # use_pretrain_variables = ["PTETHCAT", "PTGENDER", "PTMARRY", "PTRACCAT", "APOE4", "AGE", "PTEDUCAT","Entorhinal", "Fusiform", "MidTemp", "Hippocampus", "Ventricles", "WholeBrain","LDELTOTAL", "TRABSCOR", "RAVLT_perc_forgetting", "RAVLT_forgetting", "RAVLT_immediate", "RAVLT_learning", "ADAS13", "ADAS11",  "ADASQ4", "mPACCdigit", "CDRSB", "FAQ", "MMSE", "mPACCtrailsB",]
    flat = parse_each_time_tabular(tabular_path, mode)
    print("FLAT x_tabular shape:", flat["x_tabular"].shape)

    temporal = parse_temporal_tabular(tabular_path, mode)
    print("Num sequences:", len(temporal["seq_tabular"]))
    print("First seq shape:", temporal["seq_tabular"][0].shape)
    print("Check same D:", temporal["seq_tabular"][0].shape[1] == flat["x_tabular"].shape[1])
    #
    #
    # use_forecast_variables = ["PTETHCAT", "PTGENDER", "PTMARRY", "PTRACCAT", "APOE4", "AGE", "PTEDUCAT","Entorhinal", "Fusiform", "MidTemp", "Hippocampus", "Ventricles", "WholeBrain","LDELTOTAL", "TRABSCOR",  "ADAS13", "mPACCdigit", "CDRSB", "FAQ", "MMSE", "mPACCtrailsB",]
    # flat = parse_each_time_tabular(tabular_path, mode, use_variables=use_pretrain_variables)
    # print("FLAT x_tabular shape:", flat["x_tabular"].shape)
    #
    # temporal = parse_temporal_tabular(tabular_path, mode, use_variables=use_pretrain_variables)
    # print("Num sequences:", len(temporal["seq_tabular"]))
    # print("First seq shape:", temporal["seq_tabular"][0].shape)
    # print("Check same D:", temporal["seq_tabular"][0].shape[1] == flat["x_tabular"].shape[1])
