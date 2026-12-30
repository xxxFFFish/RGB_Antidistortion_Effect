import argparse
import csv
import os
import sys
import time
from itertools import zip_longest
from pathlib import Path

import numpy as np


CUTLINE = '--------------------------------'

DEFAULT_OUTPUT_NAME = 'distortion_raw_data.csv'
CHANNEL_FILES = (
    ('R', 'red.txt'),
    ('G', 'green.txt'),
    ('B', 'blue.txt'),
)


def _open_text_auto(filepath: Path):
    """Open a text file, handling UTF-16 (common in ZEMAX) and UTF-8/ANSI."""
    with open(filepath, 'rb') as fb:
        bom = fb.read(2)
    if bom in (b'\xff\xfe', b'\xfe\xff'):
        return open(filepath, 'r', encoding='utf-16', errors='replace')
    return open(filepath, 'r', encoding='utf-8', errors='replace')


def parse_zemax_txt(filepath: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse the first data block of a ZEMAX Field Curvature / Distortion text file.

    Extracts the 'X Angle (deg)' and 'Real Height' columns from the first
    wavelength block only (stops at the first blank or non-data line after
    data begins, which handles multi-wavelength exports like green.txt).

    Returns:
        (fov_deg, real_height): two 1D float64 numpy arrays.
    """
    angle_col = None
    height_col = None
    fov_list: list[float] = []
    height_list: list[float] = []
    in_data = False

    with _open_text_auto(filepath) as f:
        for raw_line in f:
            line = raw_line.strip('\r\n')

            if not in_data:
                if '\t' in line:
                    headers = [h.strip() for h in line.split('\t')]
                    a_idx = None
                    h_idx = None
                    for idx, name in enumerate(headers):
                        low = name.lower()
                        if low == 'x angle (deg)' or (a_idx is None and 'angle (deg)' in low):
                            a_idx = idx
                        if low == 'real height':
                            h_idx = idx
                    if a_idx is not None and h_idx is not None:
                        angle_col = a_idx
                        height_col = h_idx
                        in_data = True
                continue

            # Reading data rows of the first block
            if not line.strip():
                if fov_list:
                    break
                continue

            parts = line.split('\t')
            if len(parts) <= max(angle_col, height_col):
                if fov_list:
                    break
                continue

            try:
                angle_val = float(parts[angle_col].strip().rstrip('%').strip())
                height_val = float(parts[height_col].strip().rstrip('%').strip())
            except ValueError:
                if fov_list:
                    break
                continue

            fov_list.append(angle_val)
            height_list.append(height_val)

    if len(fov_list) < 2:
        raise ValueError(f"Failed to parse valid distortion data from: {filepath}")

    return np.array(fov_list, dtype=np.float64), np.array(height_list, dtype=np.float64)


def _fov_matches(a: np.ndarray, b: np.ndarray, atol: float = 1e-9) -> bool:
    return a.shape == b.shape and bool(np.allclose(a, b, atol=atol, rtol=0.0))


def _fmt(val) -> str:
    if val is None:
        return ''
    return f'{val:.8f}'


def parse_raw_data(input_dir: Path, output_path: Path) -> Path:
    """Parse raw .txt file(s) in input_dir and generate distortion_raw_data.csv.

    Output format:
      - 1 txt file present -> 2 columns: FOV, Real_Height
      - red.txt, green.txt, blue.txt with identical FOV -> 4 columns: FOV, R_Real, G_Real, B_Real
      - red.txt, green.txt, blue.txt with different FOV -> 6 columns: R_FOV, R_Real, G_FOV, G_Real, B_FOV, B_Real
    """
    rgb_paths = {ch: input_dir / fname for ch, fname in CHANNEL_FILES}
    has_all_rgb = all(p.is_file() for p in rgb_paths.values())

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if has_all_rgb:
        r_fov, r_real = parse_zemax_txt(rgb_paths['R'])
        g_fov, g_real = parse_zemax_txt(rgb_paths['G'])
        b_fov, b_real = parse_zemax_txt(rgb_paths['B'])

        if _fov_matches(r_fov, g_fov) and _fov_matches(g_fov, b_fov):
            print(f"Detected 3 RGB txt files with identical FOV ({len(r_fov)} points) -> 4-column CSV")
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['FOV', 'R_Real', 'G_Real', 'B_Real'])
                for fov, r, g, b in zip(r_fov, r_real, g_real, b_real):
                    writer.writerow([_fmt(fov), _fmt(r), _fmt(g), _fmt(b)])
        else:
            print(
                f"Detected 3 RGB txt files with different FOV "
                f"(R:{len(r_fov)}, G:{len(g_fov)}, B:{len(b_fov)} points) -> 6-column CSV"
            )
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['R_FOV', 'R_Real', 'G_FOV', 'G_Real', 'B_FOV', 'B_Real'])
                for rf, rr, gf, gr, bf, br in zip_longest(
                    r_fov, r_real, g_fov, g_real, b_fov, b_real, fillvalue=None
                ):
                    writer.writerow([_fmt(rf), _fmt(rr), _fmt(gf), _fmt(gr), _fmt(bf), _fmt(br)])
        return output_path

    # Otherwise, look for a single .txt file in input_dir
    txt_files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == '.txt')
    if len(txt_files) == 1:
        single_file = txt_files[0]
        fov, real = parse_zemax_txt(single_file)
        print(f"Detected 1 txt file ({single_file.name}, {len(fov)} points) -> 2-column CSV")
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['FOV', 'Real_Height'])
            for a, h in zip(fov, real):
                writer.writerow([_fmt(a), _fmt(h)])
        return output_path

    if len(txt_files) == 0:
        raise FileNotFoundError(f"No .txt raw data files found in: {input_dir}")

    found_names = ', '.join(p.name for p in txt_files)
    raise ValueError(
        f"Expected either 1 .txt file or all 3 RGB files (red.txt, green.txt, blue.txt) in {input_dir}, "
        f"but found: {found_names}"
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Parse raw optical distortion .txt file(s) into distortion_raw_data.csv'
    )
    parser.add_argument(
        '-I', '--input-dir',
        type=str,
        default=None,
        help='Directory containing raw .txt files (default: script directory)'
    )
    parser.add_argument(
        '-O', '--output',
        type=str,
        default=None,
        help=f'Output CSV file path (default: <input-dir>/{DEFAULT_OUTPUT_NAME})'
    )
    return parser


def main():
    print(CUTLINE)
    print('Start Parse Raw Data Process')
    start_time = time.time()

    script_dir = Path(__file__).resolve().parent
    args = build_argparser().parse_args()

    input_dir = Path(args.input_dir).resolve() if args.input_dir else script_dir
    output_path = Path(args.output).resolve() if args.output else (input_dir / DEFAULT_OUTPUT_NAME)

    try:
        out = parse_raw_data(input_dir, output_path)
        print(f"Saved parsed raw data -> {out}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    consume_time = time.time() - start_time
    print('End Parse Raw Data Process')
    print('Consume time: %.4fs' % (consume_time))
    print(CUTLINE)


if __name__ == '__main__':
    main()
