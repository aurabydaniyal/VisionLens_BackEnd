"""100% Ephemeral RAM CV pipeline: image validation, preprocessing, YOLO26 ONNX detector & RAM cropper."""

from __future__ import annotations

import io
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Standard 80 COCO class names matching YOLO26 ONNX output indices 0..79
COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

COCO_CATEGORY_MAP: dict[str, list[str]] = {
    "person": ["living thing", "person"],
    **{c: ["vehicle", "transport"] for c in ("bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat")},
    **{c: ["outdoor", "object"] for c in ("traffic light", "fire hydrant", "stop sign", "parking meter", "bench")},
    **{c: ["living thing", "animal"] for c in ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe")},
    **{c: ["accessory", "object"] for c in ("backpack", "umbrella", "handbag", "tie", "suitcase")},
    **{c: ["sports", "object"] for c in ("frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket")},
    **{c: ["kitchenware", "object"] for c in ("bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl")},
    **{c: ["food", "object"] for c in ("banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake")},
    **{c: ["furniture", "household"] for c in ("chair", "couch", "bed", "dining table", "toilet")},
    "potted plant": ["living thing", "plant"],
    **{c: ["electronics", "object"] for c in ("tv", "laptop", "mouse", "remote", "keyboard", "cell phone")},
    **{c: ["appliance", "household"] for c in ("microwave", "oven", "toaster", "sink", "refrigerator")},
    **{c: ["household", "object"] for c in ("book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush")},
}

YOLO26_DOWNLOAD_SOURCES: tuple[tuple[str, str], ...] = (
    (
        "/tmp/yolo26s.onnx",
        "https://huggingface.co/prithivMLmods/YOLO26-ONNX/resolve/main/yolo26s/yolo26s.onnx",
    ),
    (
        "/tmp/yolo26s.onnx",
        "https://huggingface.co/zwh20081/yolo26-onnx/resolve/main/yolo26s.onnx",
    ),
    (
        "/tmp/yolo26n.onnx",
        "https://huggingface.co/prithivMLmods/YOLO26-ONNX/resolve/main/yolo26n/yolo26n.onnx",
    ),
)


class InvalidImageError(Exception):
    """Raised when uploaded image bytes fail magic-byte, size, or decode validation."""


@dataclass
class YOLODetection:
    raw_class: str
    categories: list[str]
    confidence: float
    bbox: list[float]  # normalized [x, y, w, h] in [0.0, 1.0]


def detect_image_mime(data: bytes) -> Optional[str]:
    """Validate actual image format via file header magic bytes."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


async def read_upload_limited(upload_file, max_bytes: int, chunk_size: int = 262_144) -> bytes:  # type: ignore[no-untyped-def]
    """Stream-read an UploadFile in 256 KB chunks, aborting BEFORE full buffering if > max_bytes."""
    buf = bytearray()
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            buf.clear()
            raise InvalidImageError(f"Upload exceeds maximum allowed size of {max_bytes} bytes.")
    return bytes(buf)


def validate_image_bytes(data: bytes, max_bytes: int) -> str:
    """Strictly validate image size, magic bytes, and decompression dimensions in RAM."""
    if not data or len(data) > max_bytes:
        raise InvalidImageError("Image is empty or exceeds maximum allowed size.")
    mime = detect_image_mime(data)
    if not mime:
        raise InvalidImageError("Unsupported image format; expected JPEG, PNG, or WEBP.")

    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > 16_777_216:
                raise InvalidImageError("Image dimensions are invalid or exceed safety cap.")
    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError("Corrupted or unreadable image payload.") from exc

    return mime


def compress_image_for_chat_cache(image_bytes: bytes, max_dim: int = 960, quality: int = 78) -> tuple[bytes, str]:
    """Shrink an uploaded chat image in RAM so ephemeral multi-turn Q&A cache stays fast and lean."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=quality, optimize=True)
        return out.getvalue(), "image/jpeg"


def enhance_frame_for_ocr(image_bytes: bytes) -> tuple[bytes, int, int]:
    """Adaptive RAM preprocessing (max_width=960px, contrast & sharpen, JPEG quality=75).

    Strictly volatile memory: explicitly frees all intermediate buffers before returning.
    Returns `(jpeg_bytes, width, height)`.
    """
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        del arr
        if img is None:
            raise InvalidImageError("OpenCV failed to decode image bytes.")

        h, w = img.shape[:2]
        max_width = 960
        if w > max_width or h > max_width:
            scale = max_width / float(max(w, h))
            resized = cv2.resize(
                img,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            del img
            img = resized
            h, w = img.shape[:2]

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        del img
        l_ch, a_ch, b_ch = cv2.split(lab)
        del lab
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_ch)
        del l_ch
        merged = cv2.merge((l_enh, a_ch, b_ch))
        del l_enh, a_ch, b_ch
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        del merged

        blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
        sharpened = cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)
        del enhanced, blur

        ok, enc = cv2.imencode(".jpg", sharpened, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        del sharpened
        if not ok:
            return image_bytes, w, h
        out_bytes = enc.tobytes()
        del enc
        return out_bytes, w, h
    except InvalidImageError:
        raise
    except Exception:
        from PIL import Image, ImageEnhance, ImageFilter, ImageOps

        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            rgb = pil_img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > 960:
                rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
                w, h = rgb.size
            rgb = ImageOps.autocontrast(rgb, cutoff=1)
            rgb = ImageEnhance.Contrast(rgb).enhance(1.18)
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=3))
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=75, optimize=True)
            out_bytes = out.getvalue()
            del rgb, out
            return out_bytes, w, h


def _compute_tap_crop_box(
    width: int, height: int, tap_x: float, tap_y: float, crop_ratio: float = 0.45
) -> tuple[int, int, int, int]:
    """Compute integer crop rectangle `(left, top, right, bottom)` centered around normalized tap."""
    tx = max(0.0, min(1.0, tap_x)) * width
    ty = max(0.0, min(1.0, tap_y)) * height
    half_w = max(96, int(width * crop_ratio * 0.5))
    half_h = max(96, int(height * crop_ratio * 0.5))
    left = max(0, int(tx - half_w))
    top = max(0, int(ty - half_h))
    right = min(width, int(tx + half_w))
    bottom = min(height, int(ty + half_h))
    if right - left < 32 or bottom - top < 32:
        return 0, 0, width, height
    return left, top, right, bottom


def crop_around_tap(
    image_bytes: bytes,
    tap_x: float,
    tap_y: float,
    crop_ratio: float = 0.45,
) -> bytes:
    """Create a silent RAM JPEG crop centered around `(tap_x, tap_y)` for vision fallback."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        left, top, right, bottom = _compute_tap_crop_box(w, h, tap_x, tap_y, crop_ratio)
        cropped = rgb.crop((left, top, right, bottom))
        if max(cropped.size) > 768:
            cropped.thumbnail((768, 768), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=86)
        return buf.getvalue()


class YOLO26ONNXDetector:
    """Ultralytics YOLO26 ONNX detector (`640x640`, NMS-free `(1, 300, 6)` + raw fallback) with small-object tuning."""

    CONF_THRESHOLD = 0.28
    NMS_IOU_THRESHOLD = 0.45
    TAP_RADIUS = 0.08
    INPUT_SIZE = 640

    def __init__(self) -> None:
        self._session = None
        self._input_name: Optional[str] = None
        self._loaded_attempted = False

    def _resolve_model_path(self) -> Optional[Path]:
        settings = get_settings()
        candidates = [
            Path(settings.YOLO_MODEL_PATH),
            Path("/tmp/yolo26s.onnx"),
            Path("/app/models/yolo26s.onnx"),
            Path("models/yolo26s.onnx"),
            Path("/tmp/yolo26n.onnx"),
            Path("/app/models/yolo26n.onnx"),
            Path("models/yolo26n.onnx"),
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 1_000_000:
                return candidate

        # On read-only serverless (Vercel), lazily cache YOLO26 ONNX into ephemeral /tmp once per warm container
        if os.getenv("VERCEL"):
            try:
                import httpx

                with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                    for target_str, url in YOLO26_DOWNLOAD_SOURCES:
                        try:
                            resp = client.get(url)
                            if resp.status_code == 200 and len(resp.content) > 1_000_000:
                                tmp_target = Path(target_str)
                                tmp_target.write_bytes(resp.content)
                                logger.info("Cached YOLO26 ONNX lazily into %s.", tmp_target)
                                return tmp_target
                        except Exception:
                            continue
            except Exception as exc:
                logger.warning("Lazy /tmp YOLO26 ONNX fetch skipped (%s).", type(exc).__name__)
        return None

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if self._loaded_attempted:
            return False
        self._loaded_attempted = True

        model_path = self._resolve_model_path()
        if model_path is None:
            logger.info("YOLO26 ONNX artifact not found locally; tap-identify will gracefully fallback.")
            return False

        try:
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            sess_opts.enable_mem_pattern = False
            sess_opts.enable_cpu_mem_arena = False
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            logger.info("Loaded YOLO26 ONNX detector from %s.", model_path)
            return True
        except Exception as exc:
            logger.warning("Failed to load YOLO26 ONNX (%s); graceful degradation enabled.", type(exc).__name__)
            self._session = None
            return False

    @staticmethod
    def _compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter_area
        return inter_area / union if union > 1e-6 else 0.0

    def _nms(
        self, detections: list[tuple[tuple[float, float, float, float], float, int]]
    ) -> list[tuple[tuple[float, float, float, float], float, int]]:
        ordered = sorted(detections, key=lambda d: d[1], reverse=True)
        kept: list[tuple[tuple[float, float, float, float], float, int]] = []
        while ordered:
            current = ordered.pop(0)
            kept.append(current)
            ordered = [
                cand
                for cand in ordered
                if cand[2] != current[2]
                or self._compute_iou(current[0], cand[0]) < self.NMS_IOU_THRESHOLD
            ]
        return kept

    def _run_pil_image(self, rgb_img) -> list[YOLODetection]:  # type: ignore[no-untyped-def]
        """Run YOLO26 ONNX inference on an in-memory PIL RGB image (supports NMS-free & raw tensors)."""
        import numpy as np
        from PIL import Image

        orig_w, orig_h = rgb_img.size
        if orig_w <= 0 or orig_h <= 0:
            return []

        # Letterbox to 640x640 preserving aspect ratio
        scale = min(self.INPUT_SIZE / orig_w, self.INPUT_SIZE / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        pad_x = (self.INPUT_SIZE - new_w) // 2
        pad_y = (self.INPUT_SIZE - new_h) // 2

        resized = rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.INPUT_SIZE, self.INPUT_SIZE), (114, 114, 114))
        canvas.paste(resized, (pad_x, pad_y))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 640, 640]
        del arr

        outputs = self._session.run(None, {self._input_name: tensor})  # type: ignore[union-attr]
        del tensor
        preds = outputs[0]
        del outputs

        if preds.ndim == 3:
            preds = preds[0]

        raw_candidates: list[tuple[tuple[float, float, float, float], float, int]] = []

        # Native YOLO26 end-to-end NMS-free output: [N, 6] => [x1, y1, x2, y2, conf, class_id]
        if preds.ndim == 2 and preds.shape[1] == 6:
            confs = preds[:, 4]
            mask = confs >= self.CONF_THRESHOLD
            for row in preds[mask]:
                x1_in, y1_in, x2_in, y2_in = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                conf = float(row[4])
                cls_id = int(round(float(row[5])))

                # Handle both 640px coordinates and normalized [0..1] exports safely
                if max(x2_in, y2_in) <= 1.5:
                    x1_in *= self.INPUT_SIZE
                    y1_in *= self.INPUT_SIZE
                    x2_in *= self.INPUT_SIZE
                    y2_in *= self.INPUT_SIZE

                x1 = (x1_in - pad_x) / scale
                y1 = (y1_in - pad_y) / scale
                x2 = (x2_in - pad_x) / scale
                y2 = (y2_in - pad_y) / scale

                nx1 = max(0.0, min(1.0, x1 / orig_w))
                ny1 = max(0.0, min(1.0, y1 / orig_h))
                nx2 = max(0.0, min(1.0, x2 / orig_w))
                ny2 = max(0.0, min(1.0, y2 / orig_h))
                if nx2 <= nx1 or ny2 <= ny1:
                    continue
                raw_candidates.append(((nx1, ny1, nx2, ny2), conf, cls_id))
            kept = self._nms(raw_candidates)
        else:
            # Fallback for raw grid export: [84, 8400] or [8400, 84]
            if preds.shape[0] == 84:
                preds = preds.T
            scores_matrix = preds[:, 4:]
            class_ids = np.argmax(scores_matrix, axis=1)
            confidences = scores_matrix[np.arange(preds.shape[0]), class_ids]
            mask = confidences >= self.CONF_THRESHOLD

            for row, conf, cls_id in zip(preds[mask], confidences[mask], class_ids[mask]):
                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                x1 = (cx - bw / 2.0 - pad_x) / scale
                y1 = (cy - bh / 2.0 - pad_y) / scale
                x2 = (cx + bw / 2.0 - pad_x) / scale
                y2 = (cy + bh / 2.0 - pad_y) / scale

                nx1 = max(0.0, min(1.0, x1 / orig_w))
                ny1 = max(0.0, min(1.0, y1 / orig_h))
                nx2 = max(0.0, min(1.0, x2 / orig_w))
                ny2 = max(0.0, min(1.0, y2 / orig_h))
                if nx2 <= nx1 or ny2 <= ny1:
                    continue
                raw_candidates.append(((nx1, ny1, nx2, ny2), float(conf), int(cls_id)))
            kept = self._nms(raw_candidates)

        results: list[YOLODetection] = []
        for (nx1, ny1, nx2, ny2), conf, cls_id in kept:
            raw_cls = COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else "object"
            cats = COCO_CATEGORY_MAP.get(raw_cls, ["object"])
            results.append(
                YOLODetection(
                    raw_class=raw_cls,
                    categories=cats,
                    confidence=round(conf, 3),
                    bbox=[
                        round(nx1, 4),
                        round(ny1, 4),
                        round(nx2 - nx1, 4),
                        round(ny2 - ny1, 4),
                    ],
                )
            )
        return results

    def detect_all(self, image_bytes: bytes) -> list[YOLODetection]:
        """Run YOLO26 ONNX detection on ephemeral RAM bytes."""
        if not self._ensure_session() or self._session is None or self._input_name is None:
            return []

        try:
            from PIL import Image

            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                return self._run_pil_image(pil_img.convert("RGB"))
        except Exception as exc:
            logger.warning("YOLO26 inference error: %s", type(exc).__name__)
            return []

    def _select_best_box_at_point(
        self, detections: list[YOLODetection], tx: float, ty: float
    ) -> Optional[YOLODetection]:
        """Pick the tightest high-confidence box at `(tx, ty)` so small objects beat giant backgrounds."""
        containing: list[YOLODetection] = []
        nearby: list[tuple[float, YOLODetection]] = []

        for det in detections:
            x, y, w, h = det.bbox
            x2, y2 = x + w, y + h
            if x <= tx <= x2 and y <= ty <= y2:
                containing.append(det)
            else:
                dx = max(x - tx, 0.0, tx - x2)
                dy = max(y - ty, 0.0, ty - y2)
                dist = math.hypot(dx, dy)
                if dist <= self.TAP_RADIUS:
                    nearby.append((dist, det))

        if containing:
            # Favor tighter/smaller objects around the exact tap point over huge background boxes
            def _tap_score(det: YOLODetection) -> float:
                x, y, w, h = det.bbox
                area = max(0.0004, w * h)
                cx, cy = x + w * 0.5, y + h * 0.5
                center_dist = math.hypot(cx - tx, cy - ty)
                return det.confidence / ((area ** 0.35) + 0.06 + center_dist * 0.35)

            return max(containing, key=_tap_score)

        if nearby:
            nearby.sort(key=lambda pair: (pair[0], -pair[1].confidence))
            return nearby[0][1]
        return None

    def _detect_in_zoomed_tap_crop(
        self, image_bytes: bytes, tx: float, ty: float
    ) -> Optional[YOLODetection]:
        """Second-pass zoomed detection around `(tx, ty)` to catch tiny or short objects."""
        try:
            from PIL import Image

            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                rgb = pil_img.convert("RGB")
                w, h = rgb.size
                left, top, right, bottom = _compute_tap_crop_box(w, h, tx, ty, crop_ratio=0.45)
                crop_w = max(1, right - left)
                crop_h = max(1, bottom - top)
                if crop_w >= w * 0.85 and crop_h >= h * 0.85:
                    return None
                cropped = rgb.crop((left, top, right, bottom))
                crop_dets = self._run_pil_image(cropped)
                if not crop_dets:
                    return None

                # Tap point mapped inside crop normalized coordinates
                rel_tx = max(0.0, min(1.0, (tx * w - left) / crop_w))
                rel_ty = max(0.0, min(1.0, (ty * h - top) / crop_h))
                best = self._select_best_box_at_point(crop_dets, rel_tx, rel_ty)
                if best is None:
                    return None

                # Map box back to full-frame normalized coordinates
                bx, by, bw, bh = best.bbox
                full_x = max(0.0, min(1.0, (left + bx * crop_w) / w))
                full_y = max(0.0, min(1.0, (top + by * crop_h) / h))
                full_w = max(0.01, min(1.0 - full_x, (bw * crop_w) / w))
                full_h = max(0.01, min(1.0 - full_y, (bh * crop_h) / h))
                return YOLODetection(
                    raw_class=best.raw_class,
                    categories=best.categories,
                    confidence=best.confidence,
                    bbox=[round(full_x, 4), round(full_y, 4), round(full_w, 4), round(full_h, 4)],
                )
        except Exception:
            return None

    def detect_at_tap(
        self, image_bytes: bytes, tap_x: float, tap_y: float
    ) -> Optional[YOLODetection]:
        """Run full-frame YOLO26 + zoomed small-object second pass around `(tap_x, tap_y)`."""
        if not self._ensure_session():
            return None

        tx = max(0.0, min(1.0, tap_x))
        ty = max(0.0, min(1.0, tap_y))

        detections = self.detect_all(image_bytes)
        best_full = self._select_best_box_at_point(detections, tx, ty) if detections else None

        # If full-frame missed OR only matched a giant background box (>42% of screen), zoom into tap crop
        full_area = (best_full.bbox[2] * best_full.bbox[3]) if best_full else 1.0
        if best_full is None or full_area > 0.42:
            zoomed = self._detect_in_zoomed_tap_crop(image_bytes, tx, ty)
            if zoomed is not None:
                zoomed_area = zoomed.bbox[2] * zoomed.bbox[3]
                if best_full is None or zoomed_area < full_area * 0.75:
                    return zoomed

        return best_full


yolo_detector = YOLO26ONNXDetector()
