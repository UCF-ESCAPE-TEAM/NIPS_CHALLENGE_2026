"""Turn one window of an emg2pose .bdf recording into the EMamba input image.

This is the EMG -> image step of the ``emamba`` model and nothing else
(``FeatureHeatmap`` and the optional resize are copied from
neuroai_jf/neuraltrain-repo/neuraltrain/models/emamba.py). No network, no weights.

    EMG window (16 electrodes x 10000 samples, 5 s @ 2 kHz)
     -> z-score of every electrode over the window
     -> RMS / MAV / STD in sliding windows (100 ms long, 20 ms apart)
     -> min-max scaling of every feature to [0, 1]
     -> image: 3 features x 16 electrodes x 250 frames
        [--image-size 224 224: bicubic resize, as in emamba_224.yaml]

Usage
-----
    python emamba_emg_image.py FILE.bdf --window 12
    python emamba_emg_image.py FILE.bdf --window 0 3 7 --out figs
    python emamba_emg_image.py FILE.bdf --window 12 --image-size 224 224
    python emamba_emg_image.py FILE.bdf --window 12 --hop-ms 100      # paper's non-overlapping windows

``--window N`` is the N-th window of the recording, counted from 0: it starts
at N * stride seconds and lasts --window-sec seconds (defaults 5 s and 5 s, so
windows do not overlap). Run with ``--list`` to print how many windows a file has.

Written per window into --out (default ./emamba_images):
    <bdf stem>_win<N>_rgb.png     the image itself, one pixel per value
                                  (red = RMS, green = MAV, blue = STD);
                                  --scale enlarges it with nearest-neighbour
    <bdf stem>_win<N>_panels.png  raw EMG and one labelled heatmap per feature
    <bdf stem>_win<N>.npy         float32 array (features, electrodes, frames),
                                  exactly what the backbone receives

Needs: numpy, torch, mne, matplotlib, pillow.
"""

from __future__ import annotations

import argparse
import typing as tp
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never open a window
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FEATURE_NAMES = ("rms", "mav", "std", "wl", "zc")


# =============================================================================
# EMG -> feature heatmap (copied from emamba.py)
# =============================================================================
class FeatureHeatmap(nn.Module):
    """Sliding-window time-domain features as an image ``(B, D, C, K)``.

    Rows are electrodes, columns are frames, the D features are the image
    channels. No parameters. The output does not depend on the input amplitude
    unit (per-channel z-score, then per-feature scaling).
    """

    def __init__(self, sfreq: float, window_ms: float = 100.0, hop_ms: float = 20.0,
                 features: tp.Sequence[str] = ("rms", "mav", "std"), feat_norm: str = "minmax",
                 channel_zscore: bool = True, eps: float = 1e-12):
        super().__init__()
        unknown = [f for f in features if f not in FEATURE_NAMES]
        if unknown or not features:
            raise ValueError(f"features must be a non-empty subset of {FEATURE_NAMES}, got {features}")
        self.window = max(1, round(window_ms * sfreq / 1000.0))
        self.hop = max(1, round(hop_ms * sfreq / 1000.0))
        self.pad = max(0, (self.window - self.hop) // 2)
        self.features, self.feat_norm = tuple(features), feat_norm
        self.channel_zscore, self.eps = channel_zscore, eps
        self.frame_rate = sfreq / self.hop

    def n_frames(self, n_samples: int) -> int:
        return (n_samples + 2 * self.pad - self.window) // self.hop + 1

    def _pool(self, v: torch.Tensor) -> torch.Tensor:              # (B, C, T) -> (B, C, K)
        return F.avg_pool1d(v, self.window, self.hop, padding=self.pad, count_include_pad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # (B, C, T)
        x = x.float()
        if self.channel_zscore:
            x = x - x.mean(dim=-1, keepdim=True)
            x = x / (x.std(dim=-1, keepdim=True) + self.eps)
        mean_sq = self._pool(x * x)
        maps = []
        for name in self.features:
            if name == "rms":
                f = torch.sqrt(mean_sq)
            elif name == "mav":
                f = self._pool(x.abs())
            elif name == "std":
                f = torch.sqrt((mean_sq - self._pool(x) ** 2).clamp_min(0.0))
            elif name == "wl":
                f = self._pool(F.pad((x[..., 1:] - x[..., :-1]).abs(), (1, 0)))
            else:  # "zc": share of sign changes in the window
                f = self._pool(F.pad((x[..., 1:] * x[..., :-1] < 0).float(), (1, 0)))
            maps.append(f)
        img = torch.stack(maps, dim=1)                             # (B, D, C, K)
        flat = img.flatten(2)
        if self.feat_norm == "minmax":                             # per sample, per feature
            lo = flat.min(dim=-1).values[..., None, None]
            hi = flat.max(dim=-1).values[..., None, None]
            return (img - lo) / (hi - lo).clamp_min(torch.finfo(img.dtype).tiny)
        mu = flat.mean(dim=-1)[..., None, None]
        sd = flat.std(dim=-1)[..., None, None]
        return (img - mu) / sd.clamp_min(torch.finfo(img.dtype).tiny)


def emg_to_image(emg: np.ndarray, sfreq: float, window_ms: float = 100.0, hop_ms: float = 20.0,
                 features: tp.Sequence[str] = ("rms", "mav", "std"), feat_norm: str = "minmax",
                 image_size: tp.Sequence[int] | None = None) -> np.ndarray:
    """EMG ``(C, T)`` -> image ``(D, H, W)`` float32, as ``EMambaModel.image`` builds it."""
    heatmap = FeatureHeatmap(sfreq, window_ms, hop_ms, features, feat_norm)
    with torch.no_grad():
        img = heatmap(torch.as_tensor(np.ascontiguousarray(emg), dtype=torch.float32)[None])
        if image_size is not None:
            img = F.interpolate(img, size=tuple(image_size), mode="bicubic", align_corners=False)
            if feat_norm == "minmax":
                img = img.clamp(0.0, 1.0)                          # bicubic overshoot
    return img[0].numpy()


# =============================================================================
# Reading a window from a .bdf file
# =============================================================================
def open_bdf(path: Path, n_emg: int = 16):
    """Open a .bdf without loading it. Returns ``(raw, emg channel names)``.

    EMG channels come from the BIDS ``*_channels.tsv`` next to the file
    (rows with type EMG); without that sidecar, the first ``n_emg`` channels.
    """
    import mne

    raw = mne.io.read_raw_bdf(path, preload=False, verbose="error")
    sidecar = path.with_name(path.name.replace("_emg.bdf", "_channels.tsv"))
    names: list[str] = []
    if sidecar != path and sidecar.is_file() and sidecar.stat().st_size:
        import pandas as pd

        chans = pd.read_csv(sidecar, sep="\t")
        names = [n for n in chans.loc[chans["type"].str.upper() == "EMG", "name"] if n in raw.ch_names]
    if not names:
        names = raw.ch_names[:n_emg]
        print(f"no usable {sidecar.name}; using the first {len(names)} channels as EMG")
    return raw, names


def window_bounds(index: int, sfreq: float, window_sec: float, stride_sec: float) -> tuple[int, int]:
    start = round(index * stride_sec * sfreq)
    return start, start + round(window_sec * sfreq)


def n_windows(n_samples: int, sfreq: float, window_sec: float, stride_sec: float) -> int:
    n_win, n_stride = round(window_sec * sfreq), round(stride_sec * sfreq)
    return 0 if n_samples < n_win else (n_samples - n_win) // n_stride + 1


# =============================================================================
# Saving
# =============================================================================
def save_rgb(img: np.ndarray, path: Path, scale: int = 1) -> None:
    """Write the image with one pixel per value. Needs 1 or 3 features and min-max scaling."""
    from PIL import Image

    arr = np.clip(np.moveaxis(img, 0, -1), 0.0, 1.0)               # (H, W, D)
    arr = np.round(arr * 255).astype(np.uint8)
    pic = Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr)
    if scale > 1:
        pic = pic.resize((pic.width * scale, pic.height * scale), Image.NEAREST)
    pic.save(path)


def save_panels(emg: np.ndarray, img: np.ndarray, features: tp.Sequence[str], sfreq: float,
                t0: float, title: str, path: Path, native_grid: bool, dpi: int = 200) -> None:
    """Raw EMG (stacked) on top, then one heatmap per feature on a shared colour scale."""
    n_ch, n_samp = emg.shape
    dur = n_samp / sfreq
    fig, axes = plt.subplots(len(features) + 1, 1, figsize=(7.2, 1.7 * (len(features) + 1) + 0.4),
                             sharex=True, constrained_layout=True)
    # ---- raw EMG, z-scored per electrode for display, first electrode on top
    z = (emg - emg.mean(-1, keepdims=True)) / (emg.std(-1, keepdims=True) + 1e-12)
    t = t0 + np.arange(n_samp) / sfreq
    for c in range(n_ch):
        axes[0].plot(t, z[c] / 12.0 - c, lw=0.3, color="0.15")
    axes[0].set_ylim(-n_ch + 0.4, 0.6)
    axes[0].set_yticks([0, -(n_ch - 1)])
    axes[0].set_yticklabels(["1", str(n_ch)])
    axes[0].set_ylabel("EMG (z-scored)\nelectrode")
    axes[0].set_title(title, loc="left", fontsize=9)
    # ---- one heatmap per feature
    vmin, vmax = (0.0, 1.0) if img.min() >= 0 and img.max() <= 1 else (None, None)
    rows = img.shape[1]
    for ax, name, f in zip(axes[1:], features, img):
        im = ax.imshow(f, aspect="auto", origin="upper", cmap="viridis", vmin=vmin, vmax=vmax,
                       interpolation="nearest", extent=(t0, t0 + dur, rows + 0.5, 0.5))
        ax.set_ylabel(f"{name.upper()}\n" + ("electrode" if native_grid else "image row"))
        ax.set_yticks([1, rows])
    axes[-1].set_xlabel("time in recording (s)")
    label = "scaled feature value (0 = window minimum, 1 = maximum)" if vmin == 0.0 else "feature value (z-score)"
    fig.colorbar(im, ax=axes[1:], shrink=0.9, pad=0.01, label=label)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# =============================================================================
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("bdf", type=Path, help="path to a *_emg.bdf file of the emg2pose dataset")
    p.add_argument("--window", type=int, nargs="+", default=[0],
                   help="window number(s), counted from 0")
    p.add_argument("--window-sec", type=float, default=5.0, help="length of one window (s)")
    p.add_argument("--stride-sec", type=float, default=None,
                   help="distance between window starts (s); default = --window-sec")
    p.add_argument("--list", action="store_true", help="print the number of windows and exit")
    p.add_argument("--out", type=Path, default=Path("emamba_images"), help="output folder")
    # image options, same names and defaults as the model config
    p.add_argument("--window-ms", type=float, default=100.0, help="feature window (ms)")
    p.add_argument("--hop-ms", type=float, default=20.0, help="feature step (ms)")
    p.add_argument("--features", nargs="+", default=["rms", "mav", "std"], choices=FEATURE_NAMES)
    p.add_argument("--feat-norm", default="minmax", choices=["minmax", "zscore"])
    p.add_argument("--image-size", type=int, nargs=2, default=None, metavar=("H", "W"),
                   help="bicubic resize, e.g. 224 224; default keeps electrodes x frames")
    p.add_argument("--scale", type=int, default=1,
                   help="enlarge the RGB png by this integer factor (nearest-neighbour)")
    p.add_argument("--n-emg", type=int, default=16, help="EMG channel count when no channels.tsv")
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()

    if not args.bdf.is_file():
        p.error(f"file not found: {args.bdf}")
    stride = args.stride_sec if args.stride_sec is not None else args.window_sec
    raw, emg_names = open_bdf(args.bdf, args.n_emg)
    sfreq = float(raw.info["sfreq"])
    total = n_windows(raw.n_times, sfreq, args.window_sec, stride)
    print(f"{args.bdf.name}: {len(emg_names)} EMG channels, {sfreq:g} Hz, "
          f"{raw.n_times / sfreq:.1f} s -> {total} windows of {args.window_sec:g} s "
          f"every {stride:g} s (numbers 0 to {total - 1})")
    if args.list:
        return
    bad = [w for w in args.window if not 0 <= w < total]
    if bad:
        p.error(f"window number(s) {bad} outside 0..{total - 1}")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.bdf.name.removesuffix(".bdf").removesuffix("_emg")
    for w in args.window:
        start, stop = window_bounds(w, sfreq, args.window_sec, stride)
        emg = raw.get_data(picks=emg_names, start=start, stop=stop)        # (C, T), volts
        if not np.isfinite(emg).all():
            print(f"window {w}: non-finite samples, skipped")
            continue
        img = emg_to_image(emg, sfreq, args.window_ms, args.hop_ms, args.features,
                           args.feat_norm, args.image_size)
        base = args.out / f"{stem}_win{w}"
        np.save(base.with_suffix(".npy"), img.astype(np.float32))
        written = [base.with_suffix(".npy").name]
        if args.feat_norm == "minmax" and len(args.features) in (1, 3):
            save_rgb(img, Path(f"{base}_rgb.png"), args.scale)
            written.append(f"{base.name}_rgb.png")
        else:
            print(f"window {w}: no RGB png (needs 1 or 3 features and --feat-norm minmax)")
        title = f"{stem}, window {w} ({start / sfreq:g} to {stop / sfreq:g} s)"
        save_panels(emg, img, args.features, sfreq, start / sfreq, title,
                    Path(f"{base}_panels.png"), args.image_size is None, args.dpi)
        written.append(f"{base.name}_panels.png")
        print(f"window {w}: image {img.shape} (features, rows, columns) -> {', '.join(written)}")
    print(f"saved in {args.out.resolve()}")


if __name__ == "__main__":
    main()
