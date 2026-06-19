# TODO: Replace every "use your database path" placeholder before running this archived preprocessing script.
# -*- coding: utf-8 -*-

"""
2025-11-17
Convert the pre-defined ADNI clips into numpy sequences
with multi-threading support
"""

import ast
import argparse
import concurrent.futures
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from tqdm import tqdm


def read_clip_table(clip_table_path):
    """Read the clip table that already contains ordered clips."""
    clip_df = pd.read_excel(clip_table_path)
    required_columns = ['Type', 'Name', 'IMGPath']
    missing_columns = [col for col in required_columns if col not in clip_df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns in clip table: {', '.join(missing_columns)}"
        )
    return clip_df


def parse_img_path_list(img_path_value):
    """Parse image path column into a Python list."""
    if isinstance(img_path_value, list):
        return img_path_value
    if isinstance(img_path_value, str):
        try:
            parsed_value = ast.literal_eval(img_path_value)
            if isinstance(parsed_value, list):
                return parsed_value
        except (ValueError, SyntaxError):
            pass
    raise ValueError(f"Cannot parse IMGPath value: {img_path_value}")


def clean_path(path_value):
    """Remove wrapping quotes and spaces from a path string."""
    if not isinstance(path_value, str):
        path_value = str(path_value)
    return path_value.strip().strip("'").strip('"')


def nii2np(dir_path, normalize=True, tgt_shape=(128, 128, 128)):
    """
    Read NIfTI files to numpy array.
    """
    default_shape = (192, 192, 192)
    nii_image = nib.load(dir_path)
    data = np.array(nii_image.get_fdata())
    if len(data.shape) == 4:
        data = data.squeeze(3)
    data_shape = data.shape

    # Crop volume from original to default shape
    for idx, each_dim in enumerate(data_shape):
        if each_dim > default_shape[idx]:
            excess = each_dim - default_shape[idx]
            trim_start = int(excess / 2)
            trim_end = trim_start + default_shape[idx]
            data = np.take(data, range(trim_start, trim_end), axis=idx)
        elif each_dim < default_shape[idx]:
            pad_pattern = [(0, 0), (0, 0), (0, 0)]
            change_dim = (
                int((default_shape[idx] - data_shape[idx]) / 2),
                default_shape[idx] - data_shape[idx]
                - int((default_shape[idx] - data_shape[idx]) / 2),
            )
            pad_pattern[idx] = change_dim
            data = np.pad(data, pad_pattern, mode='constant', constant_values=0)

    # Resample if target shape differs from default
    if tgt_shape != default_shape:
        zoom_factors = [tgt_shape[i] / default_shape[i] for i in range(3)]
        data = zoom(data, zoom_factors, order=3, mode='constant', cval=0.0)

        # Ensure exact target shape
        if data.shape != tgt_shape:
            for idx in range(3):
                if data.shape[idx] > tgt_shape[idx]:
                    excess = data.shape[idx] - tgt_shape[idx]
                    trim_start = int(excess / 2)
                    trim_end = trim_start + tgt_shape[idx]
                    data = np.take(data, range(trim_start, trim_end), axis=idx)
                elif data.shape[idx] < tgt_shape[idx]:
                    pad_pattern = [(0, 0), (0, 0), (0, 0)]
                    deficit = tgt_shape[idx] - data.shape[idx]
                    pad_before = int(deficit / 2)
                    pad_after = deficit - pad_before
                    pad_pattern[idx] = (pad_before, pad_after)
                    data = np.pad(
                        data, pad_pattern, mode='constant', constant_values=0
                    )

    # Normalize
    if normalize:
        data = (data - data.min()) / (data.max() - data.min())
    return data


def process_single_sequence(task):
    """
    Process a single sequence for multi-threading.
    """
    seq_images = []
    try:
        for rel_path in task['seq_img_paths']:
            cleaned_path = clean_path(rel_path)
            if os.path.isabs(cleaned_path):
                nii_path = cleaned_path
            else:
                nii_path = os.path.join(task['adni_data_root'], cleaned_path)

            if not os.path.exists(nii_path):
                raise FileNotFoundError(f"NIfTI file not found: {nii_path}")

            img_data = nii2np(nii_path, tgt_shape=task['tgt_shape'])
            seq_images.append(img_data)

        if not task['dry_run']:
            np.savez_compressed(
                task['out_file_path'],
                seq_imgs=np.array(seq_images, dtype=np.float32),
            )

        return {'status': 'success', 'name': task['out_name']}
    except Exception as exc:  # pylint: disable=broad-except
        return {
            'status': 'failed',
            'name': task['out_name'],
            'error': str(exc),
        }


def process_seq_data(
    clip_df,
    data_path,
    output_path,
    visit_length=4,
    dry_run=False,
    tgt_shape=(128, 128, 128),
    num_workers=10,
):
    """
    Process and save ADNI image sequences defined in the clip table.
    """
    os.makedirs(output_path, exist_ok=True)
    sequence_tasks = []
    skipped_sequences = 0

    for _, row in clip_df.iterrows():
        row_type = str(row['Type']).strip().lower()
        seq_name = str(row['Name']).strip()
        adni_data_root = data_path
        img_paths = parse_img_path_list(row['IMGPath'])

        if visit_length and len(img_paths) != visit_length:
            skipped_sequences += 1
            print(
                f"Skipping {seq_name} ({row_type}) due to unexpected visit length: "
                f"{len(img_paths)}"
            )
            continue

        type_dir = os.path.join(output_path, row_type)
        os.makedirs(type_dir, exist_ok=True)

        task = {
            'seq_img_paths': img_paths,
            'out_file_path': os.path.join(type_dir, f"{seq_name}.npz"),
            'out_name': seq_name,
            'dry_run': dry_run,
            'tgt_shape': tgt_shape,
            'adni_data_root': adni_data_root,
        }
        sequence_tasks.append(task)

    if not sequence_tasks:
        print("No sequences to process. Please check the clip table.")
        return {'total': 0, 'failed': 0, 'skipped': skipped_sequences}

    failed_sequences = []
    print(f"Processing {len(sequence_tasks)} sequences with {num_workers} workers...")
    with tqdm(total=len(sequence_tasks), desc="Processing Sequences") as pbar:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=num_workers
        ) as executor:
            futures = {
                executor.submit(process_single_sequence, task): task
                for task in sequence_tasks
            }
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                pbar.update(1)
                if result['status'] != 'success':
                    failed_sequences.append(result)

    if failed_sequences and not dry_run:
        log_path = os.path.join(output_path, "failed_sequences.log")
        with open(log_path, 'w', encoding='utf-8') as log_file:
            log_file.write(
                f"Total failed sequences: {len(failed_sequences)}\n\n"
            )
            for item in failed_sequences:
                log_file.write(
                    f"{item['name']}: {item.get('error', 'Unknown error')}\n"
                )

    print("Sequence processing completed!")
    print(f"Successful sequences: {len(sequence_tasks) - len(failed_sequences)}")
    print(f"Failed sequences: {len(failed_sequences)}")
    print(f"Skipped sequences: {skipped_sequences}")

    return {
        'total': len(sequence_tasks),
        'failed': len(failed_sequences),
        'skipped': skipped_sequences,
    }


def parse_volume_shape(shape_str):
    """Parse volume shape string to tuple."""
    shape_str = shape_str.strip().replace('(', '').replace(')', '').replace(' ', '')
    return tuple(int(x) for x in shape_str.split(','))


def parse_args():
    parser = argparse.ArgumentParser(description='Process ADNI sequence dataset.')
    parser.add_argument(
        '--output_path',
        type=str,
        default="ADNI_seq",
        help='Path to save processed sequence data (default: ADNI_seq)',
    )
    parser.add_argument(
        '--clip_table',
        type=str,
        default='ADNI/ADNI_convert_seq/combine_clips.xlsx',
        help='Path to the Excel file that stores the clip definitions',
    )
    parser.add_argument(
        '--data_path', 
        type=str,
        default="use your database path",
        help='Path to ADNI data directory')
    
    parser.add_argument(
        '--visit_length',
        type=int,
        default=4,
        help='Number of visits per sequence (default: 4)',
    )
    parser.add_argument(
        '--volume_shape',
        type=str,
        default="(128,128,128)",
        help='Target volume shape for resampling (default: "(128,128,128)")',
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Run without actually saving sequences',
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=10,
        help='Number of worker threads (default: 10)',
    )

    return parser.parse_args()


def main():
    args = parse_args()

    tgt_shape = parse_volume_shape(args.volume_shape)
    os.makedirs(args.output_path, exist_ok=True)

    clip_df = read_clip_table(args.clip_table)
    print("Clip table loaded successfully.")

    process_seq_data(
        clip_df=clip_df,
        data_path=args.data_path,
        output_path=args.output_path,
        visit_length=args.visit_length,
        dry_run=args.dry_run,
        tgt_shape=tgt_shape,
        num_workers=args.num_workers,
    )

    print("All sequences processed.")


if __name__ == "__main__":
    main()
