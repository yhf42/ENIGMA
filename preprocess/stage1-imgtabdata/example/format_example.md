# Data Format Example

Under the ADNI data use and sharing terms, real `.npz`, `.npy`, and patient-level table rows
cannot be redistributed in this repository. Authorized users should request
access and download the source data through the official ADNI/LONI IDA data
access process. For reproducibility, the expected dataset format is shown below.

Example `ADNI/ADNI_convert_seq` directory structure:

```text
ADNI/ADNI_convert_seq/
├── combine_clips.xlsx
├── combine_clip_addSeg.xlsx
├── train/
│   └── <DEIDENTIFIED_SUBJECT>_convert_0.npz
├── validation/
│   └── <DEIDENTIFIED_SUBJECT>_constant_0.npz
└── test/
    └── <DEIDENTIFIED_SUBJECT>_convert_0.npz
```



A processed image file has this structure:

```python
npz = np.load("<data_root>/<split>/<Name>.npz")
seq_imgs = npz["seq_imgs"]
# shape: (4, 128, 128, 128)
# dtype: float32
# value range: [0, 1] after per-volume min-max normalization
```

A matching row in `combine_clip_addSeg.xlsx` must contain at least:

```text
Type, Name, Time, Label, IMGPath, PTID,
APOE4, AGE, PTEDUCAT, PTETHCAT, PTGENDER, PTMARRY, PTRACCAT,
Entorhinal-Seg, Fusiform-Seg, MidTemp-Seg, Hippocampus-Seg, Ventricles-Seg,
WholeBrain-Seg, New-Amygdala-Seg, New-Parahippocampal-Seg, New-Precuneus-Seg,
New-Superior-Parietal, New-LateralVentricle-Seg, New-FrontalLobe-Seg,
New-TemporalLobe-Seg, New-ParietalLobe-Seg, eTIV-seg,
LDELTOTAL, TRABSCOR, FAQ, ADAS13, MMSE, CDRSB
```
De-identified example row from `combine_clip_addSeg.xlsx`. This is a real
convert-format row with one missing value (`LDELTOTAL` at the second timepoint);
subject identifiers and scan dates are replaced with placeholders.

| Type | Name | Time | Label | IMGPath | PTID | ConvertStatus | AGE | PTGENDER | APOE4 | PTEDUCAT | PTETHCAT | PTMARRY | PTRACCAT | LDELTOTAL | TRABSCOR | FAQ | ADAS13 | MMSE | CDRSB | Hippocampus-Seg | Ventricles-Seg | eTIV-seg |
|---|---|---|---|---|---|---|---:|---|---:|---:|---|---|---|---|---|---|---|---|---|---|---|---|
| test | `<DEIDENTIFIED_SUBJECT>_convert_0` | `[0.0, 0.5, 2.0, 3.0]` | `[1, 1, 1, 2]` | `['<DEIDENTIFIED_SUBJECT>/<DATE_1>/t1_1mm_mni.nii', '<DEIDENTIFIED_SUBJECT>/<DATE_2>/t1_1mm_mni.nii', '<DEIDENTIFIED_SUBJECT>/<DATE_3>/t1_1mm_mni.nii', '<DEIDENTIFIED_SUBJECT>/<DATE_4>/t1_1mm_mni.nii']` | `<DEIDENTIFIED_SUBJECT>` | convert | 76.9 | Male | 0 | 16 | Not Hisp/Latino | Married | White | `[0.0, 'N/A', 0.0, 0.0]` | `[48.0, 56.0, 60.0, 55.0]` | `[0.0, 1.0, 3.0, 1.0]` | `[18.33, 16.33, 19.33, 23.33]` | `[27.0, 26.0, 25.0, 25.0]` | `[0.5, 1.0, 1.0, 3.0]` | `[5096.577, 5130.347, 4928.793, 4712.352]` | `[64753.689, 64995.662, 69001.385, 70964.182]` | `[1637842.533, 1626432.426, 1627655.005, 1628153.855]` |
