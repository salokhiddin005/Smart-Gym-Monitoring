"""Crop an image or video and blur or remove its background.

Detects input type from the file extension. Images use a per-frame mask write;
videos run the segmenter on every frame and stream the result through OpenCV's
VideoWriter (preferring H.264, falling back to mp4v).

Modes:
    blur          — Gaussian blur on the *background* (foreground stays sharp).
                    Uses MediaPipe Selfie Segmentation per frame.
    remove        — Replace background. Image: transparent PNG. Video: solid black.
    region-blur   — User draws one rectangle on the input (or first frame for
                    video); only that rectangle is blurred, the rest of the
                    frame stays sharp. Useful for hiding a license plate, a
                    name on a wall, etc. No segmentation, no foreground/background.

For interactive cropping (blur/remove modes only), the user picks a rectangle
on the first frame and the same rectangle is applied to every subsequent frame.

Usage:
    python scripts/bg_edit.py photo.jpg                          # blur background
    python scripts/bg_edit.py photo.jpg --mode region-blur       # blur a chosen rect
    python scripts/bg_edit.py clip.mp4                           # blur background
    python scripts/bg_edit.py clip.mp4 --mode region-blur        # blur a fixed region
    python scripts/bg_edit.py clip.mp4 --mode remove             # solid black bg
    python scripts/bg_edit.py clip.mp4 --no-crop                 # full frame
    python scripts/bg_edit.py clip.mp4 --blur-strength 51        # heavier blur
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from mediapipe.python.solutions import selfie_segmentation as _ss
except ImportError:  # pragma: no cover
    import mediapipe as _mediapipe

    _ss = _mediapipe.solutions.selfie_segmentation


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
PREFERRED_CODECS = ("avc1", "H264", "mp4v")


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS


def _open_writer(path: str, fps: float, w: int, h: int) -> tuple[Any, str]:
    """Open a VideoWriter, trying H.264 first and falling back to mp4v."""
    for codec in PREFERRED_CODECS:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if writer.isOpened():
            return writer, codec
    raise RuntimeError(f"Could not open any video codec for {path}")


# ── Image helpers ────────────────────────────────────────────────────────────


def interactive_crop(image: np.ndarray) -> np.ndarray | None:
    """Open an OpenCV window so the user can drag a crop rectangle on a still."""
    print("Drag a rectangle, then press ENTER to confirm (or ESC/c to cancel).", file=sys.stderr)
    x, y, w, h = cv2.selectROI(
        "Crop — drag rectangle, ENTER to confirm",
        image,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    return image[int(y) : int(y + h), int(x) : int(x + w)]


def segment_foreground(image: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Return a boolean mask: True where MediaPipe thinks pixels are foreground."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with _ss.SelfieSegmentation(model_selection=1) as seg:
        result = seg.process(rgb)
    return result.segmentation_mask > threshold


def blur_background(image: np.ndarray, mask: np.ndarray, kernel: int = 31) -> np.ndarray:
    if kernel % 2 == 0:
        kernel += 1
    blurred = cv2.GaussianBlur(image, (kernel, kernel), 0)
    return np.where(mask[..., None], image, blurred)


def remove_background_image(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """BGRA with transparent background where mask is False (image only)."""
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    bgra[..., 3] = mask.astype(np.uint8) * 255
    return bgra


# ── Region-blur helpers (no segmentation) ────────────────────────────────────


def select_blur_region(
    image: np.ndarray,
    title: str = "Blur region — drag rectangle, ENTER to confirm",
) -> tuple[int, int, int, int] | None:
    """Open an OpenCV window so the user can drag a rectangle to blur."""
    print(
        "Drag a rectangle around the area to BLUR. ENTER to confirm (ESC/c to cancel).",
        file=sys.stderr,
    )
    x, y, w, h = cv2.selectROI(title, image, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    return int(x), int(y), int(w), int(h)


def apply_region_blur(
    frame: np.ndarray,
    region: tuple[int, int, int, int],
    kernel: int = 31,
) -> np.ndarray:
    """Return a copy of `frame` with `region` Gaussian-blurred and the rest untouched."""
    if kernel % 2 == 0:
        kernel += 1

    fh, fw = frame.shape[:2]
    x, y, rw, rh = region
    # Clamp to frame bounds (in case the rectangle hangs over the edge)
    x0 = max(int(x), 0)
    y0 = max(int(y), 0)
    x1 = min(int(x + rw), fw)
    y1 = min(int(y + rh), fh)
    if x1 <= x0 or y1 <= y0:
        return frame.copy()

    out = frame.copy()
    roi = out[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (kernel, kernel), 0)
    return out


# ── Video helpers ────────────────────────────────────────────────────────────


def select_video_crop(input_path: Path) -> tuple[int, int, int, int] | None:
    """Open the first frame for ROI selection. Returns (x, y, w, h) or None."""
    cap = cv2.VideoCapture(str(input_path))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        sys.exit(f"Could not read first frame of {input_path}")

    print(
        "Drag rectangle on first frame, ENTER to confirm (ESC/c to cancel). "
        "Same crop applies to every frame.",
        file=sys.stderr,
    )
    x, y, w, h = cv2.selectROI(
        "Crop first frame — same applies to all frames",
        frame,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    return int(x), int(y), int(w), int(h)


def _read_first_frame(input_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(input_path))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        sys.exit(f"Could not read first frame of {input_path}")
    return frame


def process_video(
    input_path: Path,
    output_path: Path,
    mode: str,
    blur_kernel: int,
    threshold: float,
    crop_box: tuple[int, int, int, int] | None,
) -> None:
    """Background-blur or background-remove a video frame-by-frame."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if crop_box is not None:
        cx, cy, cw, ch = crop_box
        out_w, out_h = cw, ch
    else:
        cx, cy, cw, ch = 0, 0, src_w, src_h
        out_w, out_h = src_w, src_h

    writer, codec = _open_writer(str(output_path), fps, out_w, out_h)
    print(f"Writing {output_path} (codec: {codec}, {total} frames at {fps:.1f} fps)", file=sys.stderr)

    n = 0
    with _ss.SelfieSegmentation(model_selection=1) as seg:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if crop_box is not None:
                frame = frame[cy : cy + ch, cx : cx + cw]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask = seg.process(rgb).segmentation_mask > threshold

            if mode == "blur":
                k = blur_kernel | 1  # force odd
                blurred = cv2.GaussianBlur(frame, (k, k), 0)
                out_frame = np.where(mask[..., None], frame, blurred)
            else:
                # mp4 has no alpha — replace background with solid black
                black = np.zeros_like(frame)
                out_frame = np.where(mask[..., None], frame, black)

            writer.write(out_frame)
            n += 1
            if total > 0 and n % 30 == 0:
                pct = 100 * n / total
                print(f"  {n}/{total} frames ({pct:.0f}%)", file=sys.stderr)

    cap.release()
    writer.release()
    print(f"Saved to {output_path} ({n} frames written)", file=sys.stderr)


def process_video_region_blur(
    input_path: Path,
    output_path: Path,
    region: tuple[int, int, int, int],
    blur_kernel: int,
) -> None:
    """Apply a fixed-rectangle blur to every frame of a video."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer, codec = _open_writer(str(output_path), fps, src_w, src_h)
    print(
        f"Writing {output_path} (codec: {codec}, region={region}, {total} frames at {fps:.1f} fps)",
        file=sys.stderr,
    )

    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out_frame = apply_region_blur(frame, region, blur_kernel)
        writer.write(out_frame)
        n += 1
        if total > 0 and n % 30 == 0:
            pct = 100 * n / total
            print(f"  {n}/{total} frames ({pct:.0f}%)", file=sys.stderr)

    cap.release()
    writer.release()
    print(f"Saved to {output_path} ({n} frames written)", file=sys.stderr)


# ── CLI ──────────────────────────────────────────────────────────────────────


def _process_image(args: argparse.Namespace) -> None:
    image = cv2.imread(str(args.input))
    if image is None:
        sys.exit(f"Could not read {args.input}. Unsupported format or corrupt file?")

    if args.mode == "region-blur":
        region = select_blur_region(image)
        if region is None:
            sys.exit("Cancelled — nothing saved.")
        result = apply_region_blur(image, region, args.blur_strength)
        out = args.output or args.input.with_name(args.input.stem + "_region-blur.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), result)
        print(f"Saved to {out}", file=sys.stderr)
        return

    if not args.no_crop:
        cropped = interactive_crop(image)
        if cropped is None:
            sys.exit("Crop cancelled — nothing saved.")
        image = cropped

    print("Running segmentation...", file=sys.stderr)
    mask = segment_foreground(image, threshold=args.threshold)

    if args.mode == "blur":
        result = blur_background(image, mask, kernel=args.blur_strength)
        default_suffix = "_blurred.jpg"
    else:
        result = remove_background_image(image, mask)
        default_suffix = "_nobg.png"

    out = args.output or args.input.with_name(args.input.stem + default_suffix)
    if args.mode == "remove" and out.suffix.lower() != ".png":
        print(
            f"Warning: --mode remove requires alpha; forcing .png instead of {out.suffix}.",
            file=sys.stderr,
        )
        out = out.with_suffix(".png")

    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), result)
    print(f"Saved to {out}", file=sys.stderr)


def _process_video(args: argparse.Namespace) -> None:
    if args.mode == "region-blur":
        first = _read_first_frame(args.input)
        region = select_blur_region(first, title="Region to blur — first frame")
        if region is None:
            sys.exit("Cancelled — nothing saved.")
        out = args.output or args.input.with_name(args.input.stem + "_region-blur.mp4")
        if out.suffix.lower() != ".mp4":
            print(f"Forcing .mp4 extension for video output (was {out.suffix}).", file=sys.stderr)
            out = out.with_suffix(".mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        process_video_region_blur(args.input, out, region, args.blur_strength)
        return

    crop_box: tuple[int, int, int, int] | None = None
    if not args.no_crop:
        crop_box = select_video_crop(args.input)
        if crop_box is None:
            sys.exit("Crop cancelled — nothing saved.")

    default_suffix = "_blurred.mp4" if args.mode == "blur" else "_nobg.mp4"
    out = args.output or args.input.with_name(args.input.stem + default_suffix)
    if out.suffix.lower() != ".mp4":
        print(f"Forcing .mp4 extension for video output (was {out.suffix}).", file=sys.stderr)
        out = out.with_suffix(".mp4")

    out.parent.mkdir(parents=True, exist_ok=True)
    process_video(
        input_path=args.input,
        output_path=out,
        mode=args.mode,
        blur_kernel=args.blur_strength,
        threshold=args.threshold,
        crop_box=crop_box,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop an image or video and blur/remove its background, "
        "or blur a fixed rectangular region.",
    )
    parser.add_argument("input", type=Path, help="Path to the input image or video.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path. Auto-derived from input + mode if omitted.",
    )
    parser.add_argument(
        "--mode",
        choices=["blur", "remove", "region-blur"],
        default="blur",
        help=(
            "Effect to apply. blur=blur background (segmentation), "
            "remove=transparent/black background, "
            "region-blur=blur a chosen rectangle. Default: blur."
        ),
    )
    parser.add_argument(
        "--blur-strength",
        type=int,
        default=31,
        help="Gaussian kernel size (auto-rounded to odd; default: 31).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Segmentation mask threshold for blur/remove modes (0-1; default: 0.5).",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Skip the interactive crop step (blur/remove modes only).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}")

    if _is_video(args.input):
        _process_video(args)
    else:
        _process_image(args)


if __name__ == "__main__":
    main()
