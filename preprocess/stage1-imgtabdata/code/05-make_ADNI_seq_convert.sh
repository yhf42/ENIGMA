#!/bin/bash
# Build ADNI_convert_seq from the four-visit clip table.
# TODO: replace "use your database path" with the preprocessed MRI root.

python preprocess/code/04-make_data_ADNI_convert_seq.py \
  --clip_table "ADNI/ADNI_convert_seq/combine_clips.xlsx" \
  --data_path "use your database path" \
  --num_workers 8 \
  --output_path "ADNI/ADNI_convert_seq" \
  --volume_shape "(128,128,128)"
