from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any
import random
import numpy as np
from PIL import Image, ImageEnhance


def _clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


@dataclass
class PairAugment:
    img_size: int
    horizontal_flip: float = 0.0
    vertical_flip: float = 0.0
    rotate_degree: float = 0.0  # +/- degrees
    brightness: float = 0.0
    contrast: float = 0.0
    gaussian_noise_std: float = 0.0
    random_crop_scale: Optional[Tuple[float, float]] = None
    enable: bool = True

    def __call__(self, img: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if not self.enable:
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
            return img, mask

        # random crop, then resize back
        if self.random_crop_scale and isinstance(self.random_crop_scale, (list, tuple)) and len(self.random_crop_scale) == 2:
            low, high = float(self.random_crop_scale[0]), float(self.random_crop_scale[1])
            low = max(0.1, min(1.0, low))
            high = max(low, min(1.0, high))
            scale = random.uniform(low, high)
            if scale < 0.999:
                w, h = img.size
                cw, ch = int(w * scale), int(h * scale)
                if cw >= 1 and ch >= 1 and cw <= w and ch <= h:
                    x0 = random.randint(0, w - cw)
                    y0 = random.randint(0, h - ch)
                    img = img.crop((x0, y0, x0 + cw, y0 + ch))
                    mask = mask.crop((x0, y0, x0 + cw, y0 + ch))

        if self.horizontal_flip > 0 and random.random() < self.horizontal_flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        if self.vertical_flip > 0 and random.random() < self.vertical_flip:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        if self.rotate_degree and self.rotate_degree > 0:
            deg = random.uniform(-float(self.rotate_degree), float(self.rotate_degree))
            img = img.rotate(deg, resample=Image.BILINEAR, expand=False, fillcolor=0)
            mask = mask.rotate(deg, resample=Image.NEAREST, expand=False, fillcolor=0)  # nearest neighbour keeps the labels

        if self.brightness and self.brightness > 0:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            img = ImageEnhance.Brightness(img).enhance(factor)

        if self.contrast and self.contrast > 0:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            img = ImageEnhance.Contrast(img).enhance(factor)

        # noise on the image only
        if self.gaussian_noise_std and self.gaussian_noise_std > 0:
            arr = np.asarray(img).astype(np.float32) / 255.0
            noise = np.random.normal(0.0, float(self.gaussian_noise_std), size=arr.shape).astype(np.float32)
            arr = _clamp01(arr + noise)
            img = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode=img.mode)

        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        if mask.size != (self.img_size, self.img_size):
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        return img, mask


def build_transforms(cfg: Dict[str, Any], img_size: int):
    cfg = cfg or {}
    enable = bool(cfg.get('enable', False))
    return PairAugment(
        img_size=img_size,
        horizontal_flip=float(cfg.get('horizontal_flip', 0.0) or 0.0),
        vertical_flip=float(cfg.get('vertical_flip', 0.0) or 0.0),
        rotate_degree=float(cfg.get('rotate_degree', 0.0) or 0.0),
        brightness=float(cfg.get('brightness', 0.0) or 0.0),
        contrast=float(cfg.get('contrast', 0.0) or 0.0),
        gaussian_noise_std=float(cfg.get('gaussian_noise_std', 0.0) or 0.0),
        random_crop_scale=tuple(cfg.get('random_crop_scale', [])) if cfg.get('random_crop_scale') else None,
        enable=enable
    )