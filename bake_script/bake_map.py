import os
import sys
import time
import argparse
import subprocess
import math
import numpy as np
import cv2


# Auxiliary Variates
CUTLINE = '--------------------------------' + '--------------------------------'

# Constants
POLYFIT_COEFFS_FILE_PATH = 'raw_data'
POLYFIT_COEFFS_FILE_NAME = 'polyfit_coeffs.npz'
FIT_SCRIPT = 'fit_data.py'
SAVE_MAP_NAME = 'map' # Final name is SAVE_MAP_NAME + g_args.map_model + g_args.minisize
SAVE_MAP_FOLDER = 'map_texture'

# Process Variates
g_args = None
g_center_shift_x = 0.0
g_center_shift_y = 0.0

g_tan_factors_base = 0.1
g_transition_start = 0.0
g_transition_end = 0.0


def parse_argument():
    global g_args

    parser = argparse.ArgumentParser(description='Bake Map Texture')

    parser.add_argument('-F', '--save-format', metavar='', type=str, choices=('png', 'bin'), default='png', help='saving format of texture [png(default), bin]')

    group = parser.add_argument_group('screen parameters')
    group.add_argument('-R', '--resolution', metavar=('WIDTH', 'HEIGHT'), nargs=2, type=int, default=(1920, 1080), help='screen resolution [default: 1920 1080]')

    group = parser.add_argument_group('map texture parameters')
    group.add_argument('-M', '--map-model', metavar='', type=str, choices=('keep_center', 'expand_edge', 'transition'), default='keep_center', help='map model [keep_center(default), expand_edge, transition]')
    group.add_argument('--minisize', action='store_true', help='is minisize?')
    group.add_argument('--mono', action='store_true', help='is mono map?')

    group = parser.add_argument_group('other parameters')
    group.add_argument('--swap-edge', action='store_true', help='swap edge with expand edge mode?')
    group.add_argument('-TR', '--transition-range', metavar=('START', 'END'), nargs=2, type=float, default=(0.2, 0.5), help='range in transition map model [default: 0.2 0.5]')

    g_args = parser.parse_args()


def get_polyfit_coeffs():
    """Load odd-degree polynomial coefficients (tan(theta) = poly(r)) from polyfit_coeffs.npz.

    Auto-runs raw_data/fit_data.py (default mode) if the npz file does not exist.

    Returns:
        (coeffs, degrees):
            coeffs:  ndarray of shape (len(degrees), 3)
            degrees: 1D int array of odd degrees
    """
    file_path = os.path.join(POLYFIT_COEFFS_FILE_PATH, POLYFIT_COEFFS_FILE_NAME)

    if not os.path.isfile(file_path):
        script_path = os.path.join(POLYFIT_COEFFS_FILE_PATH, FIT_SCRIPT)
        # Find none polyfit coeffs file, need to execute fit script.
        subprocess.run([sys.executable, script_path])

    if not os.path.isfile(file_path):
        print('Get %s error' % (file_path))
        return np.array([]), np.array([], dtype=np.int32)

    data = np.load(file_path)
    coeffs = np.asarray(data['coeffs'], dtype=np.float64)
    degrees = np.asarray(data['degrees'], dtype=np.int32)

    if coeffs.ndim == 1:
        coeffs = coeffs[:, np.newaxis]

    if coeffs.shape[1] == 1:
        if not g_args.mono:
            print('Note: single-channel coeffs detected; duplicating across R/G/B channels')
        coeffs = np.repeat(coeffs, 3, axis=1)

    return coeffs, degrees


def eval_odd_poly(coeffs_ch: np.ndarray, degrees: np.ndarray, x):
    """Evaluate tan(theta) = sum(coeffs_ch[k] * r**degrees[k])."""
    x_arr = np.asarray(x, dtype=np.float64)
    result = np.zeros_like(x_arr, dtype=np.float64)
    for c, d in zip(coeffs_ch, degrees):
        result += c * (x_arr ** int(d))
    return result


def get_deriv_at_zero(coeffs_ch: np.ndarray, degrees: np.ndarray) -> float:
    """Return polynomial derivative at r=0 (the d=1 coefficient)."""
    for c, d in zip(coeffs_ch, degrees):
        if int(d) == 1:
            return float(c)
    raise ValueError('Degree 1 term is required for derivative at origin')


def get_r_from_pixel(x: float, y: float):
    _x = float(x) - g_center_shift_x
    _y = float(y) - g_center_shift_y
    return math.sqrt(_x*_x + _y*_y)


def get_tan_factor_based_on_keeping_center(coeffs_ch: np.ndarray, degrees: np.ndarray):
    deriv_center = get_deriv_at_zero(coeffs_ch, degrees)

    # delta_tan_r_center / delta_real_r_center = deriv_center
    # delta_tan_r_center = delta_r_center_map / tan_factor
    # Keep center factor is 1: delta_r_center_map / delta_real_r_center = 1
    # tan_factor = 1 / deriv_center

    return 1.0 / deriv_center


def get_tan_factor_based_on_expanding_edge(coeffs_ch: np.ndarray, degrees: np.ndarray):
    r_edge_x = get_r_from_pixel(0, g_args.resolution[1] / 2)
    tan_r_edge_x = float(eval_odd_poly(coeffs_ch, degrees, r_edge_x))

    r_edge_y = get_r_from_pixel(g_args.resolution[0] / 2, 0)
    tan_r_edge_y = float(eval_odd_poly(coeffs_ch, degrees, r_edge_y))

    # tan_r_edge = r_edge_map / tan_factor
    # expand edge to screen edge: r_edge_map = r_edge
    # tan_factor = r_edge / tan_r_edge

    if g_args.swap_edge:
        return min(r_edge_x / tan_r_edge_x, r_edge_y / tan_r_edge_y)

    return max(r_edge_x / tan_r_edge_x, r_edge_y / tan_r_edge_y)


def set_tan_factors(coeffs: np.ndarray, degrees: np.ndarray):
    global g_tan_factors_base
    global g_transition_start
    global g_transition_end

    match g_args.map_model:
        case 'keep_center':
            g_tan_factors_base = get_tan_factor_based_on_keeping_center(coeffs[:, 1], degrees)

        case 'expand_edge' | 'transition':
            if g_args.mono:
                g_tan_factors_base = get_tan_factor_based_on_expanding_edge(coeffs[:, 1], degrees)
            else:
                tan_factors = np.array([
                    get_tan_factor_based_on_expanding_edge(coeffs[:, 0], degrees),
                    get_tan_factor_based_on_expanding_edge(coeffs[:, 1], degrees),
                    get_tan_factor_based_on_expanding_edge(coeffs[:, 2], degrees),
                ])

                g_tan_factors_base = float(tan_factors.max())

        case _:
            g_tan_factors_base = 0.1

    r_max = get_r_from_pixel(0, 0)
    g_transition_start = g_args.transition_range[0] * r_max
    g_transition_end = g_args.transition_range[1] * r_max


def get_antidistortion_map_texture_based_on_minisize(coeffs: np.ndarray, degrees: np.ndarray):
    # Only need to calculate 1/4 area by symmetry
    texture_width = g_args.resolution[0] >> 1
    texture_height = g_args.resolution[1] >> 1

    texture = np.zeros([texture_height, texture_width * 3, 4], dtype=np.uint8, order='C')

    # Filter 45 degree symmetry direction area
    filter_refrence = texture_width - texture_height
    x_grid, y_grid = np.meshgrid(
        np.arange(texture_width, dtype=np.float64),
        np.arange(texture_height, dtype=np.float64)
    )
    if filter_refrence >= 0:
        mask = x_grid <= (y_grid + filter_refrence)
    else:
        mask = (x_grid - filter_refrence) >= y_grid

    r_preset = np.sqrt((x_grid - g_center_shift_x) ** 2 + (y_grid - g_center_shift_y) ** 2)
    r_active = r_preset[mask]

    for i in range(0, 3):
        if g_args.mono and i != 1:
            continue

        tan_active = eval_odd_poly(coeffs[:, i], degrees, r_active)
        ratio_active = np.divide(
            g_tan_factors_base * tan_active,
            r_active,
            out=np.ones_like(r_active, dtype=np.float64),
            where=r_active > 0.0
        )

        if g_args.map_model == 'transition':
            below_start = r_active < g_transition_start
            in_trans = (~below_start) & (r_active < g_transition_end)
            ratio_active[below_start] = 1.0
            if np.any(in_trans):
                alpha = (r_active[in_trans] - g_transition_start) / (g_transition_end - g_transition_start)
                ratio_active[in_trans] = (1.0 - alpha) + alpha * ratio_active[in_trans]

        # Pack float32 ratio into 4 uint8 channels (little-endian IEEE 754)
        packed = np.ascontiguousarray(ratio_active, dtype='<f4').view(np.uint8).reshape(-1, 4)

        x_offset = i * texture_width
        channel_slice = texture[:, x_offset:x_offset + texture_width, :]
        channel_slice[mask] = packed

    return texture


def get_antidistortion_map_texture_based_on_quarter(coeffs: np.ndarray, degrees: np.ndarray):
    # Only need to calculate 1/4 area by symmetry
    texture = get_antidistortion_map_texture_based_on_minisize(coeffs, degrees)
    texture_width = texture.shape[1] // 3
    texture_height = texture.shape[0]

    # Filter 45 degree symmetry direction area
    filter_refrence = texture_width - texture_height

    for i in range(0, 3):
        if g_args.mono and i != 1:
            continue

        x_offset = i * texture_width

        for y in range(0, texture_height):
            for x in range(0, texture_width):
                if filter_refrence >= 0:
                    if x > y + filter_refrence:
                        x_mirror = y + filter_refrence
                        y_mirror = x - filter_refrence
                        texture[y, x + x_offset, :] = texture[y_mirror, x_mirror + x_offset, :]
                elif x - filter_refrence < y:
                    x_mirror = y - filter_refrence
                    y_mirror = x + filter_refrence
                    texture[y, x + x_offset, :] = texture[y_mirror, x_mirror + x_offset, :]

    return texture


def get_antidistortion_map_texture(coeffs: np.ndarray, degrees: np.ndarray):
    if g_args.minisize:
        return get_antidistortion_map_texture_based_on_minisize(coeffs, degrees)
    else:
        return get_antidistortion_map_texture_based_on_quarter(coeffs, degrees)


def save_texture(file_name: str, texture: np.ndarray):
    if not os.path.exists(SAVE_MAP_FOLDER):
        os.makedirs(SAVE_MAP_FOLDER)

    if g_args.mono:
        file_full_name = file_name + '_mono_' + g_args.map_model
        texture = texture[:, g_args.resolution[0] >> 1:g_args.resolution[0], :]
    else:
        file_full_name = file_name + '_' + g_args.map_model

    if (g_args.map_model == 'expand_edge' or g_args.map_model == 'transition') and g_args.swap_edge:
        file_full_name += '_swap_edge'

    if g_args.minisize:
        file_full_name += '_minisize'

    match g_args.save_format:
        case 'png':
            save_file_name = SAVE_MAP_FOLDER + '/' + file_full_name + '.png'
            bgra_texture = cv2.cvtColor(texture, cv2.COLOR_RGBA2BGRA) # Default color order in OpenCV is BGR
            cv2.imwrite(save_file_name, bgra_texture)
            print('Save %s success' % (save_file_name))

        case 'bin':
            save_file_name = SAVE_MAP_FOLDER + '/' + file_full_name + '.bin'
            texture.tofile(save_file_name)
            print('Save %s success' % (save_file_name))

        case _:
            print('Error format %s' % (g_args.save_format))


if __name__ == '__main__':
    print(CUTLINE)
    print('Start Bake Antidistortion Map')
    start_time = time.time()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    parse_argument()

    print('Map resolution: %dx%d' % (g_args.resolution[0], g_args.resolution[1]))
    print('Map model: %s' % (g_args.map_model))
    print('Minisize: %s' % (g_args.minisize))
    print('Mono: %s' % (g_args.mono))

    # Preset parameters
    g_center_shift_x = (g_args.resolution[0] - 1)*0.5
    g_center_shift_y = (g_args.resolution[1] - 1)*0.5

    polyfit_coeffs, polyfit_degrees = get_polyfit_coeffs()
    if polyfit_coeffs.ndim == 2 and polyfit_coeffs.shape[0] >= 1 and polyfit_coeffs.shape[1] == 3:
        print('Loaded coeffs: degrees=%s' % (polyfit_degrees.tolist()))
        set_tan_factors(polyfit_coeffs, polyfit_degrees)

        print('Map tan factors base: %f' % (g_tan_factors_base))
        if g_args.map_model == 'transition':
            print('Transition range: [%f,%f]' % (g_transition_start, g_transition_end))

        map_texture = get_antidistortion_map_texture(polyfit_coeffs, polyfit_degrees)
        if map_texture.size > 0:
            save_texture(SAVE_MAP_NAME, map_texture)
        else:
            print('Bake map texture failed')

    consume_time = time.time() - start_time
    print('End Bake Antidistortion Map')
    print('Consume time: %.4fs' % (consume_time))
    print(CUTLINE)
