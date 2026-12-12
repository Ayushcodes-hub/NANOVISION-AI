import io
import os
import threading
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "dinov2_pcb_detector_best.pth"

CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper"
]

NUM_CLASSES = 6
NUM_QUERIES = 100
HIDDEN_DIM = 256
TILE = 518
STRIDE = 388
CONFIDENCE_THRESHOLD = float(os.getenv("NANOVISION_CONFIDENCE_THRESHOLD", "0.25"))
NMS_THRESHOLD = 0.50

torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, layers):
        super().__init__()
        modules = []
        for i in range(layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == layers - 1 else hidden_dim
            modules.append(nn.Linear(in_dim, out_dim))
            if i < layers - 1:
                modules.append(nn.ReLU())
        self.network = nn.Sequential(*modules)

    def forward(self, x):
        return self.network(x)

class DINOv2PCBDETR(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        self.input_projection = nn.Linear(768, HIDDEN_DIM)
        self.row_embedding = nn.Embedding(37, HIDDEN_DIM // 2)
        self.col_embedding = nn.Embedding(37, HIDDEN_DIM // 2)
        self.query_embedding = nn.Embedding(NUM_QUERIES, HIDDEN_DIM)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=HIDDEN_DIM,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=6,
            norm=nn.LayerNorm(HIDDEN_DIM)
        )
        self.class_head = nn.Linear(HIDDEN_DIM, NUM_CLASSES + 1)
        self.box_head = MLP(HIDDEN_DIM, HIDDEN_DIM, 4, 3)

    def positional_encoding(self, device):
        rows = torch.arange(37, device=device)
        cols = torch.arange(37, device=device)
        row_pos = self.row_embedding(rows)
        col_pos = self.col_embedding(cols)
        pos = torch.cat([
            row_pos[:, None, :].expand(37, 37, -1),
            col_pos[None, :, :].expand(37, 37, -1)
        ], dim=-1)
        return pos.reshape(1, 37 * 37, HIDDEN_DIM)

    def forward(self, pixel_values):
        features = self.backbone(
            pixel_values=pixel_values,
            interpolate_pos_encoding=True
        ).last_hidden_state

        features = features[:, 1:, :]
        memory = self.input_projection(
            features.to(dtype=self.input_projection.weight.dtype)
        )
        memory = memory + self.positional_encoding(memory.device)

        queries = self.query_embedding.weight.unsqueeze(0)
        queries = queries.expand(pixel_values.shape[0], -1, -1)

        decoded = self.decoder(tgt=queries, memory=memory)

        return {
            "pred_logits": self.class_head(decoded),
            "pred_boxes": self.box_head(decoded).sigmoid()
        }

_model = None
_model_error = None
_lock = threading.Lock()

def load_model():
    global _model, _model_error

    if _model is not None:
        return _model

    with _lock:
        if _model is not None:
            return _model

        if _model_error:
            raise RuntimeError(_model_error)

        try:
            if not CHECKPOINT.is_file():
                raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT}")

            config = AutoConfig.from_pretrained(
                "facebook/dinov2-base",
                revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415"
            )

            backbone = Dinov2Model(config)
            detector = DINOv2PCBDETR(backbone)

            try:
                checkpoint = torch.load(
                    CHECKPOINT,
                    map_location="cpu",
                    weights_only=True
                )
            except TypeError:
                checkpoint = torch.load(CHECKPOINT, map_location="cpu")

            if isinstance(checkpoint, dict):
                state = checkpoint
                for key in (
                    "model_state_dict",
                    "state_dict",
                    "model",
                    "model_state"
                ):
                    if key in checkpoint and isinstance(checkpoint[key], dict):
                        state = checkpoint[key]
                        break
            else:
                raise RuntimeError("Unsupported checkpoint format.")

            if not isinstance(state, dict):
                raise RuntimeError("Checkpoint does not contain a state dictionary.")

            # Remove common training-wrapper prefixes only when every key has them.
            for prefix in ("module.", "model."):
                if state and all(k.startswith(prefix) for k in state):
                    state = {k[len(prefix):]: v for k, v in state.items()}

            _expected = set(detector.state_dict())
            _pairs = (
                (".attention.q_proj.", ".attention.attention.query."),
                (".attention.k_proj.", ".attention.attention.key."),
                (".attention.v_proj.", ".attention.attention.value."),
                (".attention.o_proj.", ".attention.output.dense."),
            )
            _compatible_state = {}
            for _key, _value in state.items():
                _new_key = _key
                if _key not in _expected:
                    for _a, _b in _pairs:
                        for _src, _dst in ((_a, _b), (_b, _a)):
                            _candidate = _key.replace(_src, _dst)
                            if _candidate != _key and _candidate in _expected:
                                _new_key = _candidate
                if _new_key in _compatible_state:
                    raise RuntimeError(f"Checkpoint key collision: {_key} -> {_new_key}")
                _compatible_state[_new_key] = _value
            detector.load_state_dict(_compatible_state, strict=True)
            detector.eval()
            detector.to("cpu")

            _model = detector
            print("NANOVISION: strict checkpoint loading successful.")
            return _model

        except Exception as exc:
            _model_error = f"{type(exc).__name__}: {exc}"
            print("NANOVISION model initialization failed:", _model_error)
            raise RuntimeError(_model_error) from exc

def model_status():
    try:
        load_model()
        return {
            "status": "ready",
            "architecture": "DINOv2 ViT-Base/14 + custom DETR",
            "device": "cpu",
            "checkpoint": CHECKPOINT.name,
            "classes": CLASSES,
            "image_size": TILE,
            "confidence_threshold": CONFIDENCE_THRESHOLD
        }
    except Exception as exc:
        return {
            "status": "error",
            "architecture": "DINOv2 ViT-Base/14 + custom DETR",
            "device": "cpu",
            "message": str(exc)
        }

def tile_starts(length):
    if length <= TILE:
        return [0]

    starts = list(range(0, length - TILE + 1, STRIDE))
    if starts[-1] != length - TILE:
        starts.append(length - TILE)
    return starts


# Reuse normalization tensors instead of recreating them for every tile.
_IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def make_tensor(image):
    image = image.convert("RGB")
    pixels = torch.from_numpy(
        __import__("numpy").array(image, dtype="uint8")
    ).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)

    return (pixels.unsqueeze(0) - _IMAGE_MEAN) / _IMAGE_STD


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0

def class_nms(detections):
    kept = []

    for class_id in range(NUM_CLASSES):
        candidates = [
            d for d in detections if d["class_id"] == class_id
        ]
        candidates.sort(key=lambda d: d["confidence"], reverse=True)

        selected = []
        while candidates:
            current = candidates.pop(0)
            selected.append(current)
            candidates = [
                item for item in candidates
                if box_iou(current["box"], item["box"]) < NMS_THRESHOLD
            ]

        kept.extend(selected)

    return sorted(
        kept,
        key=lambda d: d["confidence"],
        reverse=True
    )


def infer_image_bytes(content):
    import time

    total_start = time.perf_counter()
    preprocess_seconds = 0.0
    inference_seconds = 0.0
    postprocess_seconds = 0.0

    detector = load_model()

    image = Image.open(io.BytesIO(content)).convert("RGB")
    width, height = image.size

    if width < 1 or height < 1:
        raise ValueError("Invalid image dimensions.")

    xs = tile_starts(width)
    ys = tile_starts(height)

    # Two tiles per forward pass is a conservative starting point
    # for CPU inference on the available machine.
    batch_size = max(
        1,
        min(4, int(os.getenv("NANOVISION_TILE_BATCH_SIZE", "2")))
    )

    tile_items = []
    for top in ys:
        for left in xs:
            tile_start = time.perf_counter()

            tile = image.crop((
                left,
                top,
                min(left + TILE, width),
                min(top + TILE, height)
            ))

            if tile.size != (TILE, TILE):
                padded = Image.new("RGB", (TILE, TILE), (0, 0, 0))
                padded.paste(tile, (0, 0))
                tile = padded

            tensor = make_tensor(tile)
            tile_items.append((left, top, tensor))

            preprocess_seconds += time.perf_counter() - tile_start

    predictions = []

    raw_class_counts = {name: 0 for name in CLASSES}
    raw_class_counts["no_object"] = 0
    raw_max_scores = {name: 0.0 for name in CLASSES}
    raw_no_object_max = 0.0
    raw_candidates = []

    # Run several independent image tiles through the same model call.
    for offset in range(0, len(tile_items), batch_size):
        batch_items = tile_items[offset:offset + batch_size]

        batch_start = time.perf_counter()
        batch_tensor = torch.cat(
            [item[2] for item in batch_items],
            dim=0
        )

        with torch.inference_mode():
            output = detector(batch_tensor)
            probabilities = output["pred_logits"].softmax(-1)
            boxes_batch = output["pred_boxes"]

        inference_seconds += time.perf_counter() - batch_start

        post_start = time.perf_counter()

        for batch_index, (left, top, _) in enumerate(batch_items):
            probabilities_one = probabilities[batch_index]
            boxes_one = boxes_batch[batch_index]

            scores, labels = probabilities_one[:, :NUM_CLASSES].max(-1)

            all_labels = probabilities_one.argmax(-1)
            for predicted_id in all_labels.tolist():
                if predicted_id == NUM_CLASSES:
                    raw_class_counts["no_object"] += 1
                else:
                    raw_class_counts[CLASSES[predicted_id]] += 1

            raw_no_object_max = max(
                raw_no_object_max,
                float(probabilities_one[:, NUM_CLASSES].max())
            )

            for class_id, class_name in enumerate(CLASSES):
                mask = labels == class_id
                if mask.any():
                    raw_max_scores[class_name] = max(
                        raw_max_scores[class_name],
                        float(scores[mask].max())
                    )

            indices = scores.topk(min(10, len(scores))).indices.tolist()
            for query_index in indices:
                raw_candidates.append({
                    "class_name": CLASSES[int(labels[query_index])],
                    "confidence": round(float(scores[query_index]), 6),
                    "tile_left": left,
                    "tile_top": top,
                    "query_index": query_index
                })

            for i in range(len(scores)):
                score = float(scores[i])

                if score < CONFIDENCE_THRESHOLD:
                    continue

                class_id = int(labels[i])
                cx, cy, bw, bh = [
                    float(v) for v in boxes_one[i]
                ]

                x1 = left + (cx - bw / 2) * TILE
                y1 = top + (cy - bh / 2) * TILE
                x2 = left + (cx + bw / 2) * TILE
                y2 = top + (cy + bh / 2) * TILE

                x1 = max(0.0, min(float(width), x1))
                y1 = max(0.0, min(float(height), y1))
                x2 = max(0.0, min(float(width), x2))
                y2 = max(0.0, min(float(height), y2))

                if x2 <= x1 or y2 <= y1:
                    continue

                predictions.append({
                    "class_id": class_id,
                    "class_name": CLASSES[class_id],
                    "confidence": round(score, 6),
                    "box": [
                        round(x1, 2),
                        round(y1, 2),
                        round(x2, 2),
                        round(y2, 2)
                    ]
                })

        postprocess_seconds += time.perf_counter() - post_start

        del output, probabilities, boxes_batch, batch_tensor

    nms_start = time.perf_counter()
    predictions = class_nms(predictions)
    postprocess_seconds += time.perf_counter() - nms_start

    total_seconds = time.perf_counter() - total_start

    raw_candidates.sort(
        key=lambda item: item["confidence"], reverse=True
    )

    return {
        "image_width": width,
        "image_height": height,
        "device": "cpu",
        "threshold": CONFIDENCE_THRESHOLD,
        "tile_count": len(tile_items),
        "tile_batch_size": batch_size,
        "forward_pass_count": (
            len(tile_items) + batch_size - 1
        ) // batch_size,
        "detection_count": len(predictions),
        "raw_diagnostics": {
            "query_count": len(tile_items) * NUM_QUERIES,
            "class_counts_by_top_probability": raw_class_counts,
            "maximum_defect_scores_by_class": {
                name: round(score, 6)
                for name, score in raw_max_scores.items()
            },
            "maximum_no_object_score": round(raw_no_object_max, 6),
            "top_10_defect_candidates_before_threshold": raw_candidates[:10]
        },
        "timing": {
            "preprocessing_seconds": round(preprocess_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "postprocessing_seconds": round(postprocess_seconds, 3),
            "total_seconds": round(total_seconds, 3)
        },
        "detections": predictions
    }
