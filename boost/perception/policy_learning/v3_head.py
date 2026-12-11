from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import PolicyLearningError


VIEW_HEIGHT = 192
VIEW_WIDTH = 256
TOKEN_COUNT = 196
TOKEN_WIDTH = 768
TOKEN_GRID = 14


def head_view_bgr(image: np.ndarray) -> np.ndarray:
    """Convert a stored/upright stereo head frame to the shared RGB head view."""
    value = np.asarray(image)
    if value.shape != (480, 1280, 3) or value.dtype != np.uint8:
        raise PolicyLearningError(f"head frame must be uint8 BGR 1280x480, got {value.shape}/{value.dtype}")
    crop = value[:, 640:1280]
    resized = cv2.resize(crop, (VIEW_WIDTH, VIEW_HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def head_view_from_rgb(left_eye_rgb: np.ndarray) -> np.ndarray:
    """Resize an already upright left-eye RGB frame to the shared head view."""
    value = np.asarray(left_eye_rgb)
    if value.shape != (480, 640, 3) or value.dtype != np.uint8:
        raise PolicyLearningError(
            f"left-eye frame must be uint8 RGB 640x480, got {value.shape}/{value.dtype}"
        )
    return cv2.resize(value, (VIEW_WIDTH, VIEW_HEIGHT), interpolation=cv2.INTER_AREA)


def head_view(jpeg_bytes: bytes) -> np.ndarray:
    payload = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None:
        raise PolicyLearningError("head JPEG could not be decoded")
    return head_view_bgr(image)


def tokens_from_views(model, views_uint8_gpu: torch.Tensor, boxes,
                      *, device: torch.device | None = None) -> torch.Tensor:
    """Run frozen Theia-base on boxed uint8 RGB views, returning fp32 patch tokens."""
    if views_uint8_gpu.ndim != 4 or tuple(views_uint8_gpu.shape[1:]) != (VIEW_HEIGHT, VIEW_WIDTH, 3):
        raise ValueError(f"views must have shape (B,192,256,3), got {tuple(views_uint8_gpu.shape)}")
    if views_uint8_gpu.dtype != torch.uint8:
        raise ValueError("views must be uint8")
    boxes_array = np.asarray(boxes, dtype=np.int32)
    if boxes_array.shape == (4,):
        boxes_array = np.broadcast_to(boxes_array, (len(views_uint8_gpu), 4))
    if boxes_array.shape != (len(views_uint8_gpu), 4):
        raise ValueError(f"boxes must have shape (B,4), got {boxes_array.shape}")
    selected_device = device or views_uint8_gpu.device
    resized = []
    for view, (x0, y0, width, height) in zip(views_uint8_gpu, boxes_array, strict=True):
        if width < 1 or height < 1 or x0 < 0 or y0 < 0 or x0 + width > VIEW_WIDTH or y0 + height > VIEW_HEIGHT:
            raise ValueError(f"crop box lies outside the 256x192 view: {(int(x0), int(y0), int(width), int(height))}")
        crop = view[int(y0):int(y0 + height), int(x0):int(x0 + width)]
        chw = crop.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
        scaled = F.interpolate(chw, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        rounded = scaled.round().clamp_(0, 255).to(torch.uint8)
        resized.append(rounded.squeeze(0).permute(1, 2, 0))
    batch = torch.stack(resized).to(device=selected_device, dtype=torch.uint8)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                         enabled=selected_device.type == "cuda"):
        output = model.forward_feature(batch)
    if output.ndim != 3 or tuple(output.shape) != (len(batch), TOKEN_COUNT, TOKEN_WIDTH):
        raise PolicyLearningError(f"Theia-base patch output must be (B,196,768), got {tuple(output.shape)}")
    return output.float()


def token_grid_affine_crop(tokens: torch.Tensor, params: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Apply per-sample random-crop geometry to cached raster-order patch tokens."""
    if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (TOKEN_COUNT, TOKEN_WIDTH):
        raise ValueError(f"tokens must have shape (B,196,768), got {tuple(tokens.shape)}")
    values = torch.as_tensor(params, dtype=torch.float32, device=tokens.device)
    if values.shape != (len(tokens), 3):
        raise ValueError(f"crop params must have shape (B,3) for (scale,cx,cy), got {tuple(values.shape)}")
    if not torch.isfinite(values).all():
        raise ValueError("crop params must be finite")
    grid_tokens = tokens.to(dtype=torch.float32).reshape(
        len(tokens), TOKEN_GRID, TOKEN_GRID, TOKEN_WIDTH).permute(0, 3, 1, 2).contiguous()
    scale, cx, cy = values.unbind(dim=1)
    theta = torch.zeros((len(tokens), 2, 3), dtype=torch.float32, device=tokens.device)
    theta[:, 0, 0] = scale
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = scale
    theta[:, 1, 2] = cy
    sampling_grid = F.affine_grid(theta, grid_tokens.shape, align_corners=False)
    cropped = F.grid_sample(grid_tokens, sampling_grid, mode="bilinear", padding_mode="border",
                            align_corners=False)
    return cropped.permute(0, 2, 3, 1).reshape(len(tokens), TOKEN_COUNT, TOKEN_WIDTH)


class HeadTokenPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_norm = nn.LayerNorm(TOKEN_WIDTH)
        self.input_projection = nn.Linear(TOKEN_WIDTH, 256)
        self.position = nn.Parameter(torch.empty(TOKEN_COUNT, 256))
        self.query = nn.Parameter(torch.empty(8, 256))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        nn.init.normal_(self.query, mean=0.0, std=0.02)
        self.attention = nn.MultiheadAttention(256, 4, batch_first=True)
        self.mlp_norm = nn.LayerNorm(256)
        self.mlp = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
        self.output_norm = nn.LayerNorm(256)
        self.output = nn.Linear(8 * 256, 128)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (TOKEN_COUNT, TOKEN_WIDTH):
            raise ValueError(f"pool input must be (B,196,768), got {tuple(tokens.shape)}")
        keys = self.input_projection(self.input_norm(tokens)) + self.position.unsqueeze(0)
        query = self.query.unsqueeze(0).expand(len(tokens), -1, -1)
        attended, _ = self.attention(query, keys, keys, need_weights=False)
        value = query + attended
        value = value + self.mlp(self.mlp_norm(value))
        return self.output(self.output_norm(value).flatten(1))
