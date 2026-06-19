from typing import List, Optional, Any, Dict, Tuple
from pathlib import Path
import json
import random
import copy
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import numpy as np
import os
import sys
from datamodule.table_fn import parse_temporal_tabular
from datamodule.variables import ADNIVar

current_path = os.path.abspath(__file__)
sys.path.append(os.path.dirname(os.path.dirname(current_path)))


def _read_caption_map(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Caption file not found: {path_obj}")
    raw = path_obj.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    data = {}
    with path_obj.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                data.update(item)
    return data


class TextTimeSeqImgTabDataset(Dataset):
    """
    Multimodal dataset for sequence-level imaging + x_tabular data + captions.

    Tabular (temporal):
      - Loaded by `parse_temporal_tabular(data_path_tabular, mode)`
      - Each sample (sequence) corresponds to one subject
      - For subject i, we have:
          seq_tabular[i]      : (T_i, D)
          seq_missing_mask[i] : (T_i, D)
          seq_time[i]         : list of length T_i
          seq_label[i]        : list of length T_i

    Imaging (temporal):
      - One npz per subject: {data_path_image}/{mode}/{name}.npz
      - npz contains `seq_imgs` with shape (T_i, ...) for that subject
      - For sequence index k, we use:
          name = seq_name[k]
        and take the full `seq_imgs` as the image sequence.
    """

    def __init__(
            self,
            data_path_image: str,
            data_path_tabular: str,
            data_path_caption: str,
            mode: str,
            eval_train_augment_rate: float = 0.0,
            corruption_rate: float = 0.0,
            eval_one_hot: bool = False,
            img_transform_train: Optional[Any] = None,
            use_variables: Tuple[str, ...] = ADNIVar.USE_PRETRAINED_VARIABLES,
            process_age: str = "default",
    ) -> None:
        """
        Parameters
        ----------
        data_path_image : str
            Root folder for npz files: {data_path_image}/{mode}/{name}.npz
        data_path_tabular : str
            Path to Excel file (e.g. combine_clips.xlsx).
        data_path_caption : str
            Path to JSON/JSONL caption mapping file.
        mode : str
            "train" / "validation" / "test"; used for both x_tabular split (Type)
            and image subfolder.
        eval_train_augment_rate : float
            Probability of applying training-time augmentation
            (image transform + x_tabular corruption).
        corruption_rate : float
            Proportion of x_tabular features to corrupt for one sequence
            (applied independently at each timepoint).
        eval_one_hot : bool
            If True, one-hot expand categorical features according to field_lengths.
        img_transform_train : callable or None
            Image-sequence transform applied with probability
            `eval_train_augment_rate` when mode == "train".
        use_variables : list[str] or None
            Optional subset of x_tabular feature names to keep (align with pretrain).
        """
        super().__init__()

        # where npz are stored: {data_path_image}/{mode}/{name}.npz
        self.data_path_image = os.path.join(data_path_image, mode)
        self.data_path_caption = data_path_caption
        self.mode = mode
        self.eval_train_augment_rate = eval_train_augment_rate
        self.process_age = process_age

        # corruption rate for x_tabular augmentation
        self.c = corruption_rate if corruption_rate is not None else 0.0
        self.eval_one_hot = eval_one_hot

        # image-sequence augmentation (applied only in training mode)
        self.img_transform_train = img_transform_train

        # ---------- 1. Tabular: use parse_temporal_tabular ----------
        temporal = parse_temporal_tabular(
            data_path_tabular,
            mode,
            use_variables=use_variables,
            process_age=process_age,
        )

        # sequence-level x_tabular: list of arrays, each (T_i, D)
        self.seq_tabular = [np.asarray(x, dtype=np.float32) for x in temporal["seq_tabular"]]
        self.seq_missing_mask = [np.asarray(x, dtype=bool) for x in temporal["seq_missing_mask"]]
        self.seq_time = temporal["seq_time"]  # list of lists
        self.seq_label = temporal["seq_label"]  # list of lists
        self.seq_name = temporal["seq_name"]  # list of subject IDs

        # shared feature info
        self.field_lengths_tabular = temporal["field_lengths"]  # (D_full,)
        self.feature_names = temporal["feature_names"]  # len D_full

        # meta / non-meta indices
        self.meta_cols = ADNIVar.meta_vars(process_age)
        self.meta_indices = [i for i, n in enumerate(self.feature_names) if n in self.meta_cols]
        self.non_meta_indices = [i for i, n in enumerate(self.feature_names) if n not in self.meta_cols]

        # adjust field lengths to align with returned tab
        self.field_lengths_tabular = temporal["field_lengths"][self.non_meta_indices]

        # flattened view, used only to compute marginal distributions for corruption
        self.data_tabular_flat = temporal["x_tabular"].astype(np.float32)
        self.missing_mask_flat = temporal["missing_mask"].astype(bool)

        # ---------- 2. Precompute marginal distributions for x_tabular augmentation ----------
        self.generate_marginal_distributions()

        # ---------- 3. Caption map ----------
        self.caption_map = _read_caption_map(data_path_caption)

    # ------------------------------------------------------------------
    # Tabular utilities: marginal distributions + corruption + one-hot
    # ------------------------------------------------------------------
    def generate_marginal_distributions(self) -> None:
        """
        Compute empirical marginal distributions for each feature
        from the flattened x_tabular view.

        After this call:
          self.marginal_distributions[i] is a 1D array of all non-missing
          values of feature i across all flattened timepoints.
        """
        data = np.array(self.data_tabular_flat)  # (N_flat, D_full)
        missing = np.array(self.missing_mask_flat, bool)  # (N_flat, D_full)

        data = data[:, self.non_meta_indices]
        missing = missing[:, self.non_meta_indices]
        data_T = data.T  # (D, N_flat)
        missing_T = missing.T  # (D, N_flat)

        marginals = []
        for feat_vals, feat_missing in zip(data_T, missing_T):
            # keep only non-missing positions for this feature
            valid_vals = feat_vals[~feat_missing]
            marginals.append(valid_vals)
        # list of length D, each element is a 1D array of valid values
        self.marginal_distributions = marginals

    def corrupt(self, subject: np.ndarray) -> np.ndarray:
        """
        Apply feature-wise corruption to a single x_tabular vector (1D).

        Steps:
          - Randomly choose a subset of feature indices (size = D * corruption_rate)
          - For each chosen index i, sample from the empirical marginal
            distribution of feature i (non-missing values only) and replace.
        """
        if self.c <= 0.0:
            return subject

        subject = copy.deepcopy(subject)
        subject = np.array(subject, copy=True)

        D = subject.shape[0]
        num_corrupt = int(D * self.c)
        if num_corrupt <= 0:
            return subject

        indices = random.sample(list(range(D)), num_corrupt)
        for i in indices:
            marg_dist = self.marginal_distributions[i]
            if marg_dist.size != 0:
                value = np.random.choice(marg_dist, size=1)
                subject[i] = value
        return subject

    def get_input_size(self) -> int:
        """
        Return the input dimension after optional one-hot expansion.
        """
        if self.eval_one_hot:
            return int(np.sum(self.field_lengths_tabular))
        else:
            return int(len(self.field_lengths_tabular))

    def one_hot_encode(self, subject: torch.Tensor) -> torch.Tensor:
        """
        One-hot encode a single x_tabular vector based on field_lengths_tabular.

        - Continuous feature: field_length == 1  -> keep scalar
        - Categorical feature: field_length > 1 -> one-hot with field_length classes
        """
        out: List[torch.Tensor] = []
        for i in range(len(subject)):
            fl = int(self.field_lengths_tabular[i])
            if fl == 1:
                out.append(subject[i].unsqueeze(0))
            else:
                code = torch.clamp(subject[i].long(), min=0, max=fl - 1)
                oh = F.one_hot(code, num_classes=fl).to(subject.dtype)
                out.append(oh)
        return torch.cat(out, dim=-1)

    def one_hot_encode_sequence(self, seq_tab: torch.Tensor) -> torch.Tensor:
        """
        One-hot encode a sequence of x_tabular vectors.

        seq_tab: (T_i, D)
        returns: (T_i, D_expanded)
        """
        encoded_list = []
        for t in range(seq_tab.shape[0]):
            encoded_list.append(self.one_hot_encode(seq_tab[t]))
        return torch.stack(encoded_list, dim=0)

    # ------------------------------------------------------------------
    # Imaging utilities: npz loading (sequence-level)
    # ------------------------------------------------------------------
    def _load_seq_imgs(self, name: str) -> np.ndarray:
        """
        Load the full image sequence for one subject.

        npz path:
          {data_path_image}/{name}.npz
        expected key:
          'seq_imgs' with shape (T_i, ...)
        """
        img_path = os.path.join(self.data_path_image, name + ".npz")
        data = np.load(img_path)["seq_imgs"]
        return data

    # ------------------------------------------------------------------
    # PyTorch Dataset interface (sequence-level)
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        # number of sequences (subjects)
        return len(self.seq_tabular)

    def __getitem__(self, index: int) -> Dict[Any, Any]:
        """
        Get one sequence (subject) by index.

        Returns
        -------
        dict with:
          img          : torch.FloatTensor, image sequence, shape (T_i, C, ...)
          tab          : torch.FloatTensor, x_tabular sequence, shape (T_i, D or D_expanded)
          missing_mask : torch.BoolTensor, shape (T_i, D)
          label        : torch.LongTensor, shape (T_i,)
          name         : subject identifier (str)
          time         : list of time values, length T_i
          time_index   : torch.LongTensor, [0, 1, ..., T_i-1]
        """
        # decide whether to apply augmentations for this sequence
        do_augment = (self.mode == 'train') and (random.random() <= self.eval_train_augment_rate)

        # --------- Imaging: full sequence ---------
        name = self.seq_name[index]
        img = torch.from_numpy(self._load_seq_imgs(name)).float()  # e.g. (T_i, 128, 128, 128)
        img = img.unsqueeze(1)
        if do_augment and self.img_transform_train is not None:
            for t in range(img.shape[0]):
                img[t] = self.img_transform_train(img[t])

        # --------- Tabular: full sequence ---------
        seq_tab_full = self.seq_tabular[index]  # (T_i, D_full)
        seq_missing_full = self.seq_missing_mask[index]  # (T_i, D_full)

        meta_np = seq_tab_full[:, self.meta_indices] if self.meta_indices else np.zeros((seq_tab_full.shape[0], 0), dtype=np.float32)
        base_seq_tab = seq_tab_full[:, self.non_meta_indices] if self.non_meta_indices else np.zeros((seq_tab_full.shape[0], 0), dtype=np.float32)
        seq_missing = seq_missing_full[:, self.non_meta_indices] if self.non_meta_indices else np.zeros_like(base_seq_tab, dtype=bool)

        # corruption is applied independently at each timepoint
        if do_augment and self.c > 0.0:
            seq_tab_list = []
            for t in range(base_seq_tab.shape[0]):
                seq_tab_list.append(self.corrupt(base_seq_tab[t]))
            seq_tab_np = np.stack(seq_tab_list, axis=0)
        else:
            seq_tab_np = base_seq_tab

        tab = torch.from_numpy(seq_tab_np.astype(np.float32))  # (T_i, D)
        missing_mask = torch.from_numpy(seq_missing.astype(bool))  # (T_i, D)
        meta_data = torch.from_numpy(meta_np.astype(np.float32))  # (T_i, meta_dim)

        # Optional one-hot expansion along feature dimension
        if self.eval_one_hot:
            tab = self.one_hot_encode_sequence(tab).to(torch.float32)  # (T_i, D_expanded)

        # --------- Label & time ---------
        # labels are sequence-level list, convert to tensor
        label_list = self.seq_label[index]  # list length T_i
        label = torch.tensor(label_list, dtype=torch.long)  # (T_i,)

        time_list = self.seq_time[index]  # python list
        time = torch.tensor(time_list, dtype=torch.float32)

        caption = self._get_caption_sequence(name, len(time_list))

        return {
            "img": img,  # (T,1,128,128,128)
            "tab": tab,  # (T,D)
            "missing_mask": missing_mask,  # (T, D)
            "meta_data": meta_data,  # (1, meta_dim)
            "label": label,  # (T,)
            "name": name,  # str
            "time": time,  # (T,)
            "caption": caption,  # list[str]
        }

    def _get_caption_sequence(self, name: str, seq_len: int) -> List[str]:
        entry = self.caption_map.get(name)
        if entry is None:
            return ["" for _ in range(seq_len)]
        if isinstance(entry, dict):
            return [str(entry.get(str(i), "")) for i in range(seq_len)]
        if isinstance(entry, list):
            values = [str(item) for item in entry]
            if len(values) >= seq_len:
                return values[:seq_len]
            return values + ["" for _ in range(seq_len - len(values))]
        return [str(entry) for _ in range(seq_len)]


if __name__ == "__main__":
    from datamodule.transform_fn import hard_img_train_transform
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    data_path_tabular = "/xxx/ADNI_convert_seq/combine_clip_addSeg.xlsx"
    data_path_image = "/xxx/ADNI_convert_seq/"
    data_path_caption = "data/textcaption_all.jsonl"
    mode = "train"

    transform = hard_img_train_transform  # should accept a sequence tensor (T, C, ...)

    dataset = TextTimeSeqImgTabDataset(
        data_path_image=data_path_image,
        data_path_tabular=data_path_tabular,
        data_path_caption=data_path_caption,
        mode=mode,
        eval_train_augment_rate=0.5,
        corruption_rate=0.1,
        eval_one_hot=False,
        img_transform_train=transform,
        use_variables=ADNIVar.USE_PRETRAINED_VARIABLES_NO_MRI
    )

    dataloader = DataLoader(
        dataset,
        batch_size=4,  # batch of sequences
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    for batch_idx, batch in tqdm(enumerate(dataloader)):
        caption = batch["caption"]
        img = batch["img"]  # (B, T_i, C, ...)  if all T_i equal; otherwise will be ragged list
        tab = batch["tab"]  # (B, T_i, D or D_expanded)
        missing_mask = batch["missing_mask"]  # (B, T_i, D)
        label = batch["label"]  # (B, T_i)
        name = batch["name"]  # list of length B
        time = batch["time"]  # (B, T_i)
