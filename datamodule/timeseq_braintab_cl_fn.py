from typing import Dict

import torch


def _sample_from_marginals(
    x_tab: torch.Tensor, missing_mask: torch.Tensor, replace_mask: torch.Tensor
) -> torch.Tensor:
    if replace_mask is None or replace_mask.sum() == 0:
        return x_tab
    out = x_tab.clone()
    _, _, num_features = x_tab.shape
    for feat_idx in range(num_features):
        valid_vals = x_tab[..., feat_idx][~missing_mask[..., feat_idx]]
        if valid_vals.numel() == 0:
            continue
        mask_feat = replace_mask[..., feat_idx]
        num_replace = int(mask_feat.sum().item())
        if num_replace == 0:
            continue
        rand_idx = torch.randint(0, valid_vals.numel(), (num_replace,), device=x_tab.device)
        out[..., feat_idx][mask_feat] = valid_vals[rand_idx]
    return out


def get_augment_views(
    x_img: torch.Tensor,
    x_tab: torch.Tensor,
    missing_mask: torch.Tensor,
    img_transform=None,
    corruption_rate: float = 0.0,
    replace_random_rate: float = 0.0,
    replace_special_rate: float = 0.5,
    augmentation_rate: float = 0.5,
    do_augment: bool = True,
) -> Dict[str, torch.Tensor]:
    if not do_augment:
        corruption_rate = 0.0
        replace_random_rate = 0.0
        replace_special_rate = 0.0
        augmentation_rate = 0.0

    img_view_orig = x_img.clone()
    if img_transform is None or not do_augment:
        img_view_aug = x_img.clone()
    else:
        batch_size, seq_len = x_img.shape[:2]
        img_view_aug_list = []
        for b_idx in range(batch_size):
            view_seq = []
            for t_idx in range(seq_len):
                img_base = x_img[b_idx, t_idx]
                if torch.rand(1).item() < augmentation_rate:
                    view = img_transform(img_base)
                else:
                    view = img_base.clone()
                view_seq.append(view)
            img_view_aug_list.append(torch.stack(view_seq, dim=0))
        img_view_aug = torch.stack(img_view_aug_list, dim=0)

    img_view_masked = img_view_orig.clone()

    tab_view_orig = x_tab.clone()
    tab_view_aug = x_tab.clone()
    if corruption_rate > 0.0:
        corrupt_mask = (torch.rand_like(x_tab) < corruption_rate) & (~missing_mask)
        tab_view_aug = _sample_from_marginals(tab_view_aug, missing_mask, corrupt_mask)

    total_rate = replace_random_rate + replace_special_rate
    if total_rate > 0.0:
        rand_vals = torch.rand_like(x_tab)
        tab_mask_random = (rand_vals < replace_random_rate) & (~missing_mask)
        tab_mask_special = (rand_vals >= replace_random_rate) & (rand_vals < total_rate) & (~missing_mask)
        tab_view_masked = x_tab.clone()
        tab_view_masked = _sample_from_marginals(tab_view_masked, missing_mask, tab_mask_random)
        tab_mask = tab_mask_random | tab_mask_special
    else:
        tab_view_masked = x_tab.clone()
        tab_mask = torch.zeros_like(x_tab, dtype=torch.bool)
        tab_mask_random = torch.zeros_like(x_tab, dtype=torch.bool)
        tab_mask_special = torch.zeros_like(x_tab, dtype=torch.bool)

    return {
        "img_view_orig": img_view_orig,
        "img_view_aug": img_view_aug,
        "img_view_masked": img_view_masked,
        "tab_view_orig": tab_view_orig,
        "tab_view_aug": tab_view_aug,
        "tab_view_masked": tab_view_masked,
        "tab_mask": tab_mask,
        "tab_mask_random": tab_mask_random,
        "tab_mask_special": tab_mask_special,
        "img_unaug": x_img,
        "tab_unaug": x_tab,
    }
