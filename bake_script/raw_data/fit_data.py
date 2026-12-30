import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


# Auxiliary Variates
CUTLINE = '--------------------------------'

# Constants & Defaults
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE_NAME = 'distortion_raw_data.csv'
PARSE_SCRIPT = 'parse_raw_data.py'
RESULT_SAVE_NAME = 'polyfit_coeffs'
FIT_FIGURE_STEM = 'fit_curve'

DEFAULT_DEGREES = [1, 3, 5, 7, 9]
DEFAULT_RESOLUTION = [1920, 1080]
DEFAULT_PIXEL_PITCH = 0.006885  # Millimeter dimension
DEFAULT_ALPHA = 1e-6


# ============================================================================
# Odd-degree polynomial fitting (Ridge regression with normalization)
# ============================================================================

def fit_poly_odd(x: np.ndarray, y: np.ndarray, degrees: list[int], alpha: float = DEFAULT_ALPHA):
    """Fit y = poly(x) with odd-only degrees via Ridge regression.

    Odd-only + no-intercept respects rotational optical symmetry:
      f(0)  = 0
      f(-x) = -f(x)

    Input x is normalized by max(|x|) for numerical stability.

    Returns:
        (coeffs_norm, degrees, norm_factor)
    """
    degrees = list(degrees)
    norm_factor = float(np.max(np.abs(x)))
    if norm_factor < 1e-30:
        return np.zeros(len(degrees), dtype=np.float64), degrees, 1.0

    x_norm = x / norm_factor
    X_poly = np.column_stack([x_norm ** d for d in degrees])

    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X_poly, y)
    return model.coef_.astype(np.float64).copy(), degrees, norm_factor


def poly_eval(coeffs_norm: np.ndarray, degrees: list[int], x, norm_factor: float = 1.0):
    """Evaluate y = sum c[i] * (x / norm_factor)^(degrees[i])."""
    x_norm = np.asarray(x, dtype=np.float64) / norm_factor
    result = np.zeros_like(x_norm, dtype=np.float64)
    for c, d in zip(coeffs_norm, degrees):
        result += c * (x_norm ** d)
    return result


def denormalize_coeffs(coeffs_norm: np.ndarray, degrees: list[int], norm_factor: float) -> np.ndarray:
    """Convert normalized coefficients to direct-evaluation form:
    y = sum c_actual[i] * x^(degrees[i])
    """
    return np.array([c / (norm_factor ** d) for c, d in zip(coeffs_norm, degrees)], dtype=np.float64)


# ============================================================================
# tan_factor computation (for summary / embedded reference)
# ============================================================================

def inv_tan_at_r(coeffs_norm: np.ndarray, degrees: list[int], norm_factor: float, tan_slope: float, r_target: float) -> float:
    """Newton solve for inverse branch (real_r = poly(tan)): find tan such that poly(tan) = r_target."""
    tan = r_target / tan_slope
    for _ in range(8):
        f = float(poly_eval(coeffs_norm, degrees, tan, norm_factor)) - r_target
        df = sum(
            c * d * ((tan / norm_factor) ** (d - 1)) / norm_factor
            for c, d in zip(coeffs_norm, degrees)
        )
        if abs(df) < 1e-30:
            break
        tan -= f / df
    return tan


def compute_tan_factor(coeffs_norm: np.ndarray, degrees: list[int], norm_factor: float,
                       mode: str, inverse: bool = False,
                       W: int = DEFAULT_RESOLUTION[0], H: int = DEFAULT_RESOLUTION[1]) -> float:
    """Compute tan_factor for keep_center or expand_edge.

    Default (inverse=False): tan(theta) = poly(real_r)
      - keep_center: tan_factor = 1 / poly'(0)
      - expand_edge: tan_edge = poly(r_edge), tan_factor = r_edge / tan_edge

    Inverse (inverse=True): real_r = poly(tan(theta))
      - keep_center: tan_factor = poly'(0)
      - expand_edge: solve poly(tan_edge) = r_edge, tan_factor = r_edge / tan_edge
    """
    cx = (W - 1) * 0.5
    cy = (H - 1) * 0.5

    # Derivative at origin: only d == 1 contributes
    poly_deriv_0 = 0.0
    for c, d in zip(coeffs_norm, degrees):
        if d == 1:
            poly_deriv_0 = float(c) / norm_factor
            break

    if mode == 'keep_center':
        if abs(poly_deriv_0) < 1e-30:
            return float('nan')
        return poly_deriv_0 if inverse else (1.0 / poly_deriv_0)

    if mode == 'expand_edge':
        r_edge_x = float(np.sqrt((0 - cx) ** 2 + (H / 2 - cy) ** 2))
        r_edge_y = float(np.sqrt((W / 2 - cx) ** 2 + (0 - cy) ** 2))

        if not inverse:
            tan_x = float(poly_eval(coeffs_norm, degrees, r_edge_x, norm_factor))
            tan_y = float(poly_eval(coeffs_norm, degrees, r_edge_y, norm_factor))
        else:
            tan_x = inv_tan_at_r(coeffs_norm, degrees, norm_factor, poly_deriv_0, r_edge_x)
            tan_y = inv_tan_at_r(coeffs_norm, degrees, norm_factor, poly_deriv_0, r_edge_y)

        return max(r_edge_x / tan_x, r_edge_y / tan_y)

    raise ValueError(f"Unknown mode: {mode}")


# ============================================================================
# Data loading (supports 2, 4, and 6 column CSV; auto-runs parser if missing)
# ============================================================================

def ensure_raw_data_csv(data_path: Path) -> Path:
    """Ensure distortion_raw_data.csv exists; auto-run parse_raw_data.py if missing."""
    if data_path.is_file():
        return data_path

    parser_script = SCRIPT_DIR / PARSE_SCRIPT
    if not parser_script.is_file():
        raise FileNotFoundError(
            f"Raw data CSV not found: {data_path}, and parser script not found: {parser_script}"
        )

    print(f"Raw data CSV not found ({data_path}), running {PARSE_SCRIPT}...")
    cmd = [sys.executable, str(parser_script), '-I', str(data_path.parent), '-O', str(data_path)]
    result = subprocess.run(cmd)
    if result.returncode != 0 or not data_path.is_file():
        raise RuntimeError(f"Failed to generate {data_path} using {PARSE_SCRIPT}")

    return data_path


def _is_ascending_wavelength_header(cols: list[str]) -> bool:
    """Detect legacy header like ['FOV', '460', '532', '620'] (B, G, R order)."""
    try:
        vals = [float(c.strip()) for c in cols]
        return len(vals) == 3 and vals[0] < vals[1] < vals[2]
    except ValueError:
        return False


def get_distortion_raw_data(filepath: Path, pixel_pitch: float):
    """Read distortion raw data from CSV.

    Supports three formats:
      2 columns: FOV, Real_Height                             -> 1 channel  (Mono)
      4 columns: FOV, R_Real, G_Real, B_Real (or FOV,460,532,620) -> 3 channels (R, G, B)
      6 columns: R_FOV, R_Real, G_FOV, G_Real, B_FOV, B_Real  -> 3 channels (R, G, B)

    Returns:
        channels: list[str]
        channel_data: dict[str, tuple[np.ndarray, np.ndarray]]
                      mapping channel name -> (tan_fov, real_r_pixels)
    """
    data_csv = pd.read_csv(filepath)
    ncols = data_csv.shape[1]

    def _extract_pair(fov_series, real_series):
        df_pair = pd.DataFrame({'fov': fov_series, 'real': real_series}).dropna()
        fov_deg = np.abs(df_pair['fov'].to_numpy(dtype=np.float64))
        tan_fov = np.tan(np.radians(fov_deg))
        real_r_px = df_pair['real'].to_numpy(dtype=np.float64) / pixel_pitch
        return tan_fov, real_r_px

    if ncols == 2:
        channels = ['Mono']
        channel_data = {
            'Mono': _extract_pair(data_csv.iloc[:, 0], data_csv.iloc[:, 1])
        }
    elif ncols == 4:
        channels = ['R', 'G', 'B']
        col_names = list(data_csv.columns[1:4])
        if _is_ascending_wavelength_header(col_names):
            # Legacy format: FOV, 460(B), 532(G), 620(R)
            r_col, g_col, b_col = 3, 2, 1
        else:
            # Standard format: FOV, R_Real, G_Real, B_Real
            r_col, g_col, b_col = 1, 2, 3

        fov_col = data_csv.iloc[:, 0]
        channel_data = {
            'R': _extract_pair(fov_col, data_csv.iloc[:, r_col]),
            'G': _extract_pair(fov_col, data_csv.iloc[:, g_col]),
            'B': _extract_pair(fov_col, data_csv.iloc[:, b_col]),
        }
    elif ncols == 6:
        channels = ['R', 'G', 'B']
        channel_data = {
            'R': _extract_pair(data_csv.iloc[:, 0], data_csv.iloc[:, 1]),
            'G': _extract_pair(data_csv.iloc[:, 2], data_csv.iloc[:, 3]),
            'B': _extract_pair(data_csv.iloc[:, 4], data_csv.iloc[:, 5]),
        }
    else:
        raise ValueError(
            f"Unsupported CSV column count: {ncols}. Expected 2, 4, or 6 columns."
        )

    return channels, channel_data


# ============================================================================
# Output saving (NPZ, CSV with explicit degrees, and fit figure)
# ============================================================================

def save_coeffs_npz(filepath: Path, degrees: list[int], coeffs_actual: np.ndarray,
                    channels: list[str], pixel_pitch: float):
    """Save coefficients with degree and channel metadata."""
    np.savez(
        filepath,
        degrees=np.array(degrees, dtype=np.int32),
        coeffs=coeffs_actual.astype(np.float64),
        channels=np.array(channels),
        pixel_pitch=np.float64(pixel_pitch),
    )
    print(f"Saved coeffs npz -> {filepath}")


def save_coeffs_csv(filepath: Path, degrees: list[int], coeffs_actual: np.ndarray,
                    channels: list[str], inverse: bool,
                    rms_errors: list[float], max_errors: list[float],
                    tf_keeps: list[float], tf_expands: list[float]):
    """Save human-readable coefficients CSV with explicit degree labels (c1, c3, ...)."""
    direction = 'inverse' if inverse else 'non-inverse'
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['parameter'] + [f'Coeffs_{ch}' for ch in channels])

        for row_idx, d in enumerate(degrees):
            writer.writerow([f'c{d}'] + [f'{coeffs_actual[row_idx, ch_idx]:.8e}' for ch_idx in range(len(channels))])

        writer.writerow(['fit_direction'] + [direction] * len(channels))
        writer.writerow(['rms_error'] + [f'{v:.8e}' for v in rms_errors])
        writer.writerow(['max_error'] + [f'{v:.8e}' for v in max_errors])
        writer.writerow(['tan_factor(keep_center)'] + [f'{v:.8e}' for v in tf_keeps])
        writer.writerow(['tan_factor(expand_edge)'] + [f'{v:.8e}' for v in tf_expands])

    print(f"Saved coeffs csv -> {filepath}")


def save_fit_figure(filepath: Path, channels: list[str], fit_records: dict,
                    degrees: list[int], inverse: bool):
    """Save a visual comparison of measured data vs fitted curves."""
    color_map = {'R': '#d62728', 'G': '#2ca02c', 'B': '#1f77b4', 'Mono': '#1f77b4'}
    fig, ax = plt.subplots(figsize=(10, 6))

    summary_lines = [
        f"Direction: {'inverse (real_r = poly(tan))' if inverse else 'non-inverse (tan = poly(real_r))'}",
        f"Degrees: {degrees}",
    ]

    for ch in channels:
        rec = fit_records[ch]
        x, y = rec['x'], rec['y']
        color = color_map.get(ch, '#333333')
        ax.scatter(x, y, c=color, s=10, alpha=0.5, label=f'{ch} measured')

        xs = np.linspace(float(x.min()), float(x.max()), 500)
        ys = poly_eval(rec['coeffs_norm'], degrees, xs, rec['norm_factor'])
        ax.plot(xs, ys, color=color, linewidth=1.6, label=f'{ch} fit (RMS={rec["rms"]:.2e})')
        summary_lines.append(
            f"{ch}: RMS={rec['rms']:.3e}, max={rec['max']:.3e}, "
            f"tf_keep={rec['tf_keep']:.4f}, tf_expand={rec['tf_expand']:.4f}"
        )

    ax.set_xlabel('tan(theta)' if inverse else 'real_r (pixels)')
    ax.set_ylabel('real_r (pixels)' if inverse else 'tan(theta)')
    ax.set_title('Optical Distortion Odd-Polynomial Fit')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.4)

    fig.text(
        0.5, -0.02, '\n'.join(summary_lines),
        ha='center', va='top', fontsize=8, fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.5)
    )
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved fit figure -> {filepath}")


# ============================================================================
# CLI
# ============================================================================

def parse_degrees(value: str) -> list[int]:
    """Parse comma-separated degree string, validating odd-only positive integers."""
    parts = [p.strip() for p in value.split(',') if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Degrees cannot be empty")
    result = []
    for p in parts:
        try:
            d = int(p)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid degree value: '{p}'")
        if d <= 0:
            raise argparse.ArgumentTypeError(f"Degree must be positive: {d}")
        if d % 2 == 0:
            raise argparse.ArgumentTypeError(f"Degree must be odd (symmetric optics): {d}")
        if d not in result:
            result.append(d)
    return sorted(result)


def parse_resolution(value: str) -> list[int]:
    parts = value.split(',')
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Resolution must have 2 values (W,H), got {len(parts)}")
    res = []
    for p in parts:
        try:
            n = int(p.strip())
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid resolution value: '{p}'")
        if n <= 0:
            raise argparse.ArgumentTypeError(f"Resolution must be positive: {n}")
        res.append(n)
    return res


def parse_positive_float(value: str) -> float:
    try:
        f = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid float value: '{value}'")
    if f <= 0:
        raise argparse.ArgumentTypeError(f"Value must be positive: {f}")
    return f


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Fit odd-degree polynomial to optical distortion raw data.'
    )
    parser.add_argument(
        '-D', '--degrees',
        type=parse_degrees,
        default=DEFAULT_DEGREES,
        help='Odd-only positive integer degrees, comma-separated (default: 1,3,5,7,9)'
    )
    parser.add_argument(
        '-I', '--inverse',
        action='store_true',
        default=False,
        help='Enable inverse fitting (real_r = poly(tan)). '
             'Omit for normal non-inverse fitting (tan = poly(real_r)).'
    )
    parser.add_argument(
        '-R', '--resolution',
        type=parse_resolution,
        default=DEFAULT_RESOLUTION,
        help='Display resolution as W,H for tan_factor reference (default: 1920,1080)'
    )
    parser.add_argument(
        '--pixel-pitch',
        type=parse_positive_float,
        default=DEFAULT_PIXEL_PITCH,
        help=f'Pixel pitch in mm (default: {DEFAULT_PIXEL_PITCH})'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default=None,
        help=f'Path to distortion raw data CSV (default: {DATA_FILE_NAME})'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=DEFAULT_ALPHA,
        help=f'Ridge regression alpha (default: {DEFAULT_ALPHA})'
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Skip saving fit curve png'
    )
    return parser


def fit_process(args):
    inverse = bool(args.inverse)
    degrees = args.degrees
    W, H = args.resolution

    data_path = Path(args.data_path).resolve() if args.data_path else (SCRIPT_DIR / DATA_FILE_NAME)
    ensure_raw_data_csv(data_path)

    channels, channel_data = get_distortion_raw_data(data_path, args.pixel_pitch)
    num_channels = len(channels)
    coeffs_actual = np.zeros((len(degrees), num_channels), dtype=np.float64)

    rms_errors: list[float] = []
    max_errors: list[float] = []
    tf_keeps: list[float] = []
    tf_expands: list[float] = []
    fit_records = {}

    direction_str = 'inverse (real_r = poly(tan))' if inverse else 'non-inverse (tan = poly(real_r))'
    print(f"Data file: {data_path}")
    print(f"Channels: {channels}")
    print(f"Fit direction: {direction_str}")
    print(f"Degrees: {degrees}")
    print(f"Pixel pitch: {args.pixel_pitch} mm")

    for ch_idx, ch in enumerate(channels):
        tan_fov, real_r_px = channel_data[ch]
        if not inverse:
            # Normal direction: screen point r -> eye incident angle tan(theta)
            x_fit, y_fit = real_r_px, tan_fov
        else:
            # Inverse direction: tan(theta) -> screen point r
            x_fit, y_fit = tan_fov, real_r_px

        coeffs_norm, degs, norm_factor = fit_poly_odd(x_fit, y_fit, degrees, alpha=args.alpha)
        c_actual = denormalize_coeffs(coeffs_norm, degs, norm_factor)
        coeffs_actual[:, ch_idx] = c_actual

        y_pred = poly_eval(coeffs_norm, degs, x_fit, norm_factor)
        res = np.abs(y_fit - y_pred)
        rms_err = float(np.sqrt(np.mean(res ** 2)))
        max_err = float(np.max(res))

        tf_keep = compute_tan_factor(coeffs_norm, degs, norm_factor, 'keep_center', inverse=inverse, W=W, H=H)
        tf_expand = compute_tan_factor(coeffs_norm, degs, norm_factor, 'expand_edge', inverse=inverse, W=W, H=H)

        rms_errors.append(rms_err)
        max_errors.append(max_err)
        tf_keeps.append(tf_keep)
        tf_expands.append(tf_expand)

        fit_records[ch] = {
            'x': x_fit,
            'y': y_fit,
            'coeffs_norm': coeffs_norm,
            'norm_factor': norm_factor,
            'rms': rms_err,
            'max': max_err,
            'tf_keep': tf_keep,
            'tf_expand': tf_expand,
        }

        print(f"  [{ch}] RMS residual: {rms_err:.6e} | max residual: {max_err:.6e} | "
              f"tf_keep={tf_keep:.4f}, tf_expand={tf_expand:.4f}")

    out_dir = SCRIPT_DIR
    suffix = '_inverse' if inverse else ''
    save_coeffs_npz(out_dir / f'{RESULT_SAVE_NAME}{suffix}.npz', degrees, coeffs_actual, channels, args.pixel_pitch)
    save_coeffs_csv(
        out_dir / f'{RESULT_SAVE_NAME}{suffix}.csv',
        degrees, coeffs_actual, channels, inverse,
        rms_errors, max_errors, tf_keeps, tf_expands
    )
    if not args.no_plot:
        save_fit_figure(out_dir / f'{FIT_FIGURE_STEM}{suffix}.png', channels, fit_records, degrees, inverse)


if __name__ == '__main__':
    print(CUTLINE)
    print('Start Fit Data Process')
    start_time = time.time()

    os.chdir(SCRIPT_DIR)
    cli_args = build_argparser().parse_args()
    fit_process(cli_args)

    consume_time = time.time() - start_time
    print('End Fit Data Process')
    print('Consume time: %.4fs' % (consume_time))
    print(CUTLINE)
