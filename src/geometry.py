"""Geometry utilities for 4-corner plate extraction, perspective warp, and quality scoring."""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional at unit-test time
    cv2 = None


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points deterministically as [top_left, top_right, bottom_right, bottom_left]."""
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if arr.shape[0] != 4:
        raise ValueError(f"Expected 4 points, got {arr.shape[0]}")

    sums = arr[:, 0] + arr[:, 1]
    diffs = arr[:, 1] - arr[:, 0]

    tl_idx = int(np.argmin(sums))
    br_idx = int(np.argmax(sums))
    tr_idx = int(np.argmin(diffs))
    bl_idx = int(np.argmax(diffs))

    chosen = [tl_idx, tr_idx, br_idx, bl_idx]
    if len(set(chosen)) == 4:
        return arr[chosen].astype(np.float32)

    # Fallback: sort clockwise around centroid starting at top-left (min x+y)
    centroid = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - centroid[1], arr[:, 0] - centroid[0])
    order = np.argsort(angles)
    ordered = arr[order]
    # In image coords (y downward), angles around centroid go:
    # ~[-pi, -pi/2] = TL, [-pi/2, 0] = TR, [0, pi/2] = BR, [pi/2, pi] = BL
    tl_pos = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -tl_pos, axis=0)
    return ordered.astype(np.float32)


def _bbox_corners(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def approximate_quad_numpy(polygon: np.ndarray) -> np.ndarray:
    """Extract an ordered 4-corner quad from an (N, 2) polygon using pure NumPy."""
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 3:
        raise ValueError(f"Polygon needs at least 3 points, got {pts.shape[0]}")
    if pts.shape[0] == 3:
        # Mirror fourth point from parallelogram estimate
        p0, p1, p2 = pts[0], pts[1], pts[2]
        p3 = p0 + p2 - p1
        return order_quad_points(np.vstack([pts, p3[None, :]]))
    if pts.shape[0] == 4:
        return order_quad_points(pts)

    sums = pts[:, 0] + pts[:, 1]
    diffs = pts[:, 1] - pts[:, 0]

    candidates = [
        int(np.argmin(sums)),   # TL
        int(np.argmin(diffs)),  # TR
        int(np.argmax(sums)),   # BR
        int(np.argmax(diffs)),  # BL
    ]

    if len(set(candidates)) == 4:
        return order_quad_points(pts[candidates])

    # Fallback: bounding box corners of the polygon if extremal indices collide
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    return _bbox_corners((x_min, y_min, x_max, y_max))


def extract_quad_from_polygon(
    polygon: np.ndarray | None,
    bbox: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Extract ordered 4-corner points from a segmentation polygon, falling back safely."""
    if polygon is None or len(polygon) < 4:
        if bbox is not None:
            return _bbox_corners(bbox)
        if polygon is not None and len(polygon) == 3:
            return approximate_quad_numpy(np.asarray(polygon, dtype=np.float32))
        raise ValueError("Cannot extract quad without polygon (>=3 pts) or bbox.")

    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] == 4:
        return order_quad_points(pts)

    if cv2 is not None:
        hull = cv2.convexHull(pts).reshape(-1, 2)
        hull_area = float(cv2.contourArea(hull))
        peri = float(cv2.arcLength(hull, True))
        if peri > 0:
            for eps in (0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12):
                approx = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
                if len(approx) == 4 and (hull_area <= 0 or float(cv2.contourArea(approx)) >= 0.6 * hull_area):
                    return order_quad_points(approx)
        rect = cv2.minAreaRect(hull)
        box = cv2.boxPoints(rect)
        return order_quad_points(box)

    return approximate_quad_numpy(pts)


def infer_plate_layout(
    corners: np.ndarray,
    class_hint: str | None = None,
    aspect_threshold: float = 2.2,
) -> str:
    """Infer '1line' vs '2line' Vietnamese plate layout from class hint or quad geometry."""
    if class_hint:
        hint = class_hint.strip().lower()
        if hint in {"lpd", "bsd", "1line", "1-line", "one_line"}:
            return "1line"
        if hint in {"lpv", "bsv", "2line", "2-line", "two_line"}:
            return "2line"

    ordered = order_quad_points(corners)
    tl, tr, br, bl = ordered
    top_w = float(np.linalg.norm(tr - tl))
    bot_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))

    avg_w = 0.5 * (top_w + bot_w)
    avg_h = max(0.5 * (left_h + right_h), 1e-6)
    return "1line" if (avg_w / avg_h) >= aspect_threshold else "2line"


def crop_bbox(image: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Crop an image safely using [x1, y1, x2, y2] bounds."""
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3]))))
    return image[y1:y2, x1:x2].copy()


def warp_plate_perspective(
    image: np.ndarray,
    corners: np.ndarray,
    plate_type: str = "2line",
    size_1line: tuple[int, int] = (320, 96),
    size_2line: tuple[int, int] = (256, 192),
) -> np.ndarray:
    """Warp a 4-corner quadrilateral plate region to a front-facing rectangle."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for warp_plate_perspective.")

    src = order_quad_points(corners)
    dst_w, dst_h = size_1line if plate_type == "1line" else size_2line
    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        image,
        matrix,
        (int(dst_w), int(dst_h)),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def enhance_plate_image(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement on LAB L-channel and mild unsharp masking."""
    if image is None or image.size == 0:
        return image
    if cv2 is None:
        return image.copy()

    if image.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        enhanced = clahe.apply(image)
    else:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)


def compute_sharpness(image: np.ndarray) -> float:
    """Compute focus sharpness score via variance of the 2D Laplacian."""
    if image is None or image.size == 0:
        return 0.0

    arr = np.asarray(image)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    if cv2 is not None:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Pure NumPy fallback (4-neighbor Laplacian)
    if arr.ndim == 3:
        gray = (
            0.114 * arr[:, :, 0].astype(np.float64)
            + 0.587 * arr[:, :, 1].astype(np.float64)
            + 0.299 * arr[:, :, 2].astype(np.float64)
        )
    else:
        gray = arr.astype(np.float64)

    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))
