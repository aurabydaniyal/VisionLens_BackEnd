"""100% Ephemeral RAM CV pipeline: image validation, OpenCV CLAHE enhancement, locked yolov8n.onnx & RAM cropper."""

from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Standard 80 COCO class names matching yolov8n.onnx output indices 0..79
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


def enhance_frame_for_ocr(image_bytes: bytes) -> tuple[bytes, int, int]:
    """Adaptive OpenCV RAM preprocessing (max_width=960px, CLAHE contrast, JPEG quality=75).

    Strictly volatile memory: explicitly frees all intermediate NumPy arrays before returning.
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

        # Adaptive lighting & local contrast enhancement on LAB luminance channel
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

        # Mild unsharp mask to crisp text edges without introducing noise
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
        # Lean serverless RAM preprocessing via Pillow (autocontrast + unsharp mask + 960px Q=75)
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


def crop_around_tap(
    image_bytes: bytes,
    tap_x: float,
    tap_y: float,
    crop_ratio: float = 0.45,
) -> bytes:
    """Create a silent RAM JPEG crop centered around `(tap_x, tap_y)` for Plus Gemini fallback."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        tx = max(0.0, min(1.0, tap_x)) * w
        ty = max(0.0, min(1.0, tap_y)) * h
        half_w = max(96, int(w * crop_ratio * 0.5))
        half_h = max(96, int(h * crop_ratio * 0.5))
        left = max(0, int(tx - half_w))
        top = max(0, int(ty - half_h))
        right = min(w, int(tx + half_w))
        bottom = min(h, int(ty + half_h))
        if right - left < 32 or bottom - top < 32:
            cropped = rgb
        else:
            cropped = rgb.crop((left, top, right, bottom))
        if max(cropped.size) > 768:
            cropped.thumbnail((768, 768))
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


class YOLOv8nONNXDetector:
    """Locked YOLOv8n ONNX detector (`640x640`, float32 NCHW, conf>=0.45, NMS IoU=0.45)."""

    CONF_THRESHOLD = 0.45
    NMS_IOU_THRESHOLD = 0.45
    TAP_RADIUS = 0.06
    INPUT_SIZE = 640

    def __init__(self) -> None:
        self._session = None
        self._input_name: Optional[str] = None
        self._loaded_attempted = False

    def _resolve_model_path(self) -> Optional[Path]:
        settings = get_settings()
        candidates = [
            Path(settings.YOLO_MODEL_PATH),
            Path("/tmp/yolov8n.onnx"),
            Path("/app/models/yolov8n.onnx"),
            Path("models/yolov8n.onnx"),
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 100_000:
                return candidate

        # On read-only serverless (Vercel), lazily cache yolov8n.onnx into ephemeral /tmp once per warm container
        import os

        if os.getenv("VERCEL"):
            tmp_target = Path("/tmp/yolov8n.onnx")
            try:
                import httpx

                with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                    resp = client.get(
                        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
                    )
                    if resp.status_code == 200 and len(resp.content) > 100_000:
                        tmp_target.write_bytes(resp.content)
                        logger.info("Cached yolov8n.onnx lazily into /tmp/yolov8n.onnx.")
                        return tmp_target
            except Exception as exc:
                logger.warning("Lazy /tmp yolov8n.onnx fetch skipped (%s).", type(exc).__name__)
        return None

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if self._loaded_attempted:
            return False
        self._loaded_attempted = True

        model_path = self._resolve_model_path()
        if model_path is None:
            logger.info("yolov8n.onnx artifact not found locally; tap-identify will gracefully fallback.")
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
            logger.info("Loaded locked yolov8n.onnx from %s.", model_path)
            return True
        except Exception as exc:
            logger.warning("Failed to load yolov8n.onnx (%s); graceful degradation enabled.", type(exc).__name__)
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

    def detect_all(self, image_bytes: bytes) -> list[YOLODetection]:
        """Run locked yolov8n.onnx detection on ephemeral RAM bytes."""
        if not self._ensure_session() or self._session is None or self._input_name is None:
            return []

        try:
            import numpy as np
            from PIL import Image

            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                rgb = pil_img.convert("RGB")
                orig_w, orig_h = rgb.size
                # Letterbox to 640x640 preserving aspect ratio
                scale = min(self.INPUT_SIZE / orig_w, self.INPUT_SIZE / orig_h)
                new_w = int(round(orig_w * scale))
                new_h = int(round(orig_h * scale))
                pad_x = (self.INPUT_SIZE - new_w) // 2
                pad_y = (self.INPUT_SIZE - new_h) // 2

                resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
                canvas = Image.new("RGB", (self.INPUT_SIZE, self.INPUT_SIZE), (114, 114, 114))
                canvas.paste(resized, (pad_x, pad_y))

                arr = np.asarray(canvas, dtype=np.float32) / 255.0
                tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 640, 640]
                del arr

            outputs = self._session.run(None, {self._input_name: tensor})
            del tensor
            preds = outputs[0]  # Expected [1, 84, 8400]
            del outputs
            if preds.ndim == 3:
                preds = preds[0]
            if preds.shape[0] == 84:
                preds = preds.T  # [8400, 84]

            raw_candidates: list[tuple[tuple[float, float, float, float], float, int]] = []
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

            del preds, scores_matrix, class_ids, confidences, mask

            kept = self._nms(raw_candidates)
            results: list[YOLODetection] = []
            for (nx1, ny1, nx2, ny2), conf, cls_id in kept:
                if 0 <= cls_id < len(COCO_CLASSES):
                    raw_cls = COCO_CLASSES[cls_id]
                else:
                    raw_cls = "object"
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
        except Exception as exc:
            logger.warning("YOLOv8n inference error: %s", type(exc).__name__)
            return []

    def detect_at_tap(
        self, image_bytes: bytes, tap_x: float, tap_y: float
    ) -> Optional[YOLODetection]:
        """Select highest-confidence box containing `(tap_x, tap_y)` or within 0.06 radius."""
        detections = self.detect_all(image_bytes)
        if not detections:
            return None

        tx = max(0.0, min(1.0, tap_x))
        ty = max(0.0, min(1.0, tap_y))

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
            return max(containing, key=lambda d: d.confidence)
        if nearby:
            nearby.sort(key=lambda pair: (-pair[1].confidence, pair[0]))
            return nearby[0][1]
        return None


yolo_detector = YOLOv8nONNXDetector()
