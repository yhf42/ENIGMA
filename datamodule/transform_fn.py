from monai.transforms import (
    Compose, RandRotate, RandFlip, RandZoom, RandAdjustContrast,
    RandShiftIntensity, RandScaleIntensity, EnsureType,ScaleIntensity
)

"""
Contrastive pretraining - Defines augmentations to be used with images during contrastive training and creates Compose.
"""
contrastive_img_train_transform = Compose([
    RandFlip(spatial_axis=[0, 1, 2], prob=0.5),  # flip according to each axis
    RandRotate(range_x=0.17, range_y=0.17, range_z=0.17, prob=0.5),  # 10° ≈ 0.17 rad
    # RandZoom(min_zoom=0.7, max_zoom=1.3, prob=0.5),  # zoom 70%～130% (not suitable for ADNI task )
    RandShiftIntensity(offsets=0.2, prob=0.5),
    RandScaleIntensity(factors=0.2, prob=0.5),
    RandAdjustContrast(gamma=(0.7, 1.3), prob=0.5),  # gamma contrast 0.7～1.3
    ScaleIntensity(minv=0.0, maxv=1.0), # norm into [0,1]
    EnsureType(data_type="tensor", track_meta=False)
])

"""
Finetuning - Defines augmentations to be used during evaluation of contrastive encoders. Typically a less sever form of contrastive augmentations.
"""
hard_img_train_transform = Compose([
    RandFlip(spatial_axis=[0, 1, 2], prob=0.5),
    RandRotate(range_x=0.2618, range_y=0.2618, range_z=0.2618, prob=0.5),  # 15° ≈ 0.2618 rad
    # RandZoom(min_zoom=0.9, max_zoom=1.1, prob=0.5), # zoom 90%～110% (not suitable for ADNI task )
    RandShiftIntensity(offsets=0.1, prob=0.5),
    RandScaleIntensity(factors=0.1, prob=0.5),
    RandAdjustContrast(gamma=(0.8, 1.2), prob=0.5),  # gamma contrast 0.8～1.2
    ScaleIntensity(minv=0.0, maxv=1.0), # norm into [0,1]
    EnsureType(data_type="tensor", track_meta=False)
])

soft_img_train_transform = Compose([
    RandRotate(range_x=0.0873, range_y=0.0873, range_z=0.0873, prob=0.5),  # 5° ≈ 0.0873 rad
    RandShiftIntensity(offsets=0.1, prob=0.5),
    RandScaleIntensity(factors=0.1, prob=0.5),
    RandAdjustContrast(gamma=(0.9, 1.1), prob=0.5),  # gamma contrast 0.9～1.1
    ScaleIntensity(minv=0.0, maxv=1.0), # norm into [0,1]
    EnsureType(data_type="tensor", track_meta=False)
])
