import cv2
import numpy as np
from scipy.fft import dctn

FEATURE_NAMES = [
    "fft_peak_ratio",
    "fft_ring_std",
    "fft_high_energy_ratio",
    "dct_hf_block_var",
    "dct_hf_block_mean",
    "sat_mean",
    "sat_std",
    "white_clip_ratio",
    "black_clip_ratio",
    "blue_red_bias",
    "laplacian_var",
    "noise_residual_std",
    "focus_uniformity",
    "chroma_corr", 
    "chroma_hf_energy_cv", 
    "fft_anisotropy"
]

CROP_DIM = 640
RESIZE_DIM = 512


def _load_native(image_path_or_array):
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
        if img is None:
            raise ValueError(f"Could not read image: {image_path_or_array}")
    else:
        img = image_path_or_array
    return img

LOG_TRANSFORM_FEATURES = [
    "dct_hf_block_var",
    "dct_hf_block_mean",
    "laplacian_var",
    "noise_residual_std"
]

def apply_log_transform(X, feature_names=FEATURE_NAMES):
    X = X.copy()
    for name in LOG_TRANSFORM_FEATURES:
        idx = feature_names.index(name)
        X[:, idx] = np.log1p(np.abs(X[:, idx]))
    return X

def _center_crop(img, size):
    h, w = img.shape[:2]
    s = min(size, h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def _resize_padded(img, dim=RESIZE_DIM):
    h, w = img.shape[:2]
    scale = dim / max(h, w)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    top = (dim - new_h) // 2
    bottom = dim - new_h - top
    left = (dim - new_w) // 2
    right = dim - new_w - left
    return cv2.copyMakeBorder(small, top, bottom, left, right, cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------
# NEW: single shared helper that computes the FFT log-magnitude once.
# Both _fft_features and _fft_angular_anisotropy now take this
# precomputed `magnitude` instead of each calling cv2.dft themselves.
# ------------------------------------------------------------------
def _fft_magnitude(gray):
    dft = cv2.dft(gray.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft, axes=(0, 1))
    mag = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    return np.log(mag + 1.0)


def _fft_features(magnitude):
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)

    low_r = 0.03 * min(h, w)
    high_r = 0.45 * min(h, w)
    ring_mask = (r > low_r) & (r < high_r)
    ring_vals = magnitude[ring_mask]

    peak_ratio = float(ring_vals.max() / (ring_vals.mean() + 1e-6))
    ring_std = float(ring_vals.std())

    total_energy = float((magnitude ** 2).sum())
    high_mask = r > (0.2 * min(h, w))
    high_energy_ratio = float((magnitude[high_mask] ** 2).sum() / (total_energy + 1e-6))

    return peak_ratio, ring_std, high_energy_ratio


def _dct_block_features(gray, block=16):
    gray = gray.astype(np.float32)
    h, w = gray.shape
    nby, nbx = h // block, w // block
    h_crop, w_crop = nby * block, nbx * block
    patches = (
        gray[:h_crop, :w_crop]
        .reshape(nby, block, nbx, block)
        .transpose(0, 2, 1, 3)
        .reshape(-1, block, block)
    )
    d = dctn(patches, axes=(1, 2), norm="ortho")
    hf = d[:, block // 2:, block // 2:]
    hf_energies = np.sum(hf ** 2, axis=(1, 2))
    return float(hf_energies.var()), float(hf_energies.mean())


def _color_features(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    sat_mean = float(sat.mean())
    sat_std = float(sat.std())
    white_clip_ratio = float(np.mean(val > 250))
    black_clip_ratio = float(np.mean(val < 5))

    b_mean = float(bgr[:, :, 0].mean())
    r_mean = float(bgr[:, :, 2].mean())
    blue_red_bias = b_mean - r_mean

    return sat_mean, sat_std, white_clip_ratio, black_clip_ratio, blue_red_bias


def _noise_residual_std(gray):
    denoised = cv2.medianBlur(gray, 3)
    residual = gray.astype(np.float32) - denoised.astype(np.float32)
    return float(residual.std())


def _focus_uniformity(gray, grid=8):
    h, w = gray.shape
    ty, tx = h // grid, w // grid
    local_vars = []
    for gy in range(grid):
        for gx in range(grid):
            tile = gray[gy * ty:(gy + 1) * ty, gx * tx:(gx + 1) * tx]
            if tile.size == 0:
                continue
            local_vars.append(cv2.Laplacian(tile, cv2.CV_64F).var())
    local_vars = np.array(local_vars)
    mean_v = local_vars.mean() + 1e-6
    return float(local_vars.std() / mean_v)


def _chroma_decorrelation_features(bgr_crop):
    b, g, r = cv2.split(bgr_crop.astype(np.float64))
    lap_b = cv2.Laplacian(b, cv2.CV_64F).flatten()
    lap_g = cv2.Laplacian(g, cv2.CV_64F).flatten()
    lap_r = cv2.Laplacian(r, cv2.CV_64F).flatten()

    corr_rg = np.corrcoef(lap_r, lap_g)[0, 1]
    corr_rb = np.corrcoef(lap_r, lap_b)[0, 1]
    corr_gb = np.corrcoef(lap_g, lap_b)[0, 1]
    mean_corr = float(np.nanmean([corr_rg, corr_rb, corr_gb]))

    energies = np.array([lap_b.var(), lap_g.var(), lap_r.var()])
    hf_energy_cv = float(energies.std() / (energies.mean() + 1e-6))

    return mean_corr, hf_energy_cv


def _fft_angular_anisotropy(magnitude):
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    theta = np.arctan2(Y - cy, X - cx)

    band_mask = (r > 0.05 * min(h, w)) & (r < 0.4 * min(h, w))
    n_bins = 12
    bin_idx = ((theta[band_mask] + np.pi) / (2 * np.pi) * n_bins).astype(int)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    energies = np.zeros(n_bins)
    vals = magnitude[band_mask]
    for k in range(n_bins):
        sel = vals[bin_idx == k]
        energies[k] = sel.sum() if len(sel) else 0.0

    anisotropy = float(energies.max() / (energies.mean() + 1e-6))
    return anisotropy


def extract_features(image_path_or_array):
    """Returns a 1D numpy array of len(FEATURE_NAMES) floats for one image."""
    img_native = _load_native(image_path_or_array)

    crop = _center_crop(img_native, CROP_DIM)
    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # NEW: compute FFT magnitude once, reuse for both FFT-based features
    magnitude = _fft_magnitude(gray_crop)

    chroma_corr, chroma_hf_cv = _chroma_decorrelation_features(crop)
    fft_anisotropy = _fft_angular_anisotropy(magnitude)
    fft_peak_ratio, fft_ring_std, fft_high_energy_ratio = _fft_features(magnitude)
    dct_hf_var, dct_hf_mean = _dct_block_features(gray_crop)
    noise_std = _noise_residual_std(gray_crop)
    lap_var = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
    focus_uniformity = _focus_uniformity(gray_crop)

    img_resized = _resize_padded(img_native, RESIZE_DIM)
    gray_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    sat_mean, sat_std, white_clip, black_clip, blue_red_bias = _color_features(img_resized)

    return np.array([
        fft_peak_ratio,
        fft_ring_std,
        fft_high_energy_ratio,
        dct_hf_var,
        dct_hf_mean,
        sat_mean,
        sat_std,
        white_clip,
        black_clip,
        blue_red_bias,
        lap_var,
        noise_std,
        focus_uniformity,
        chroma_corr, chroma_hf_cv, fft_anisotropy
    ], dtype=np.float64)