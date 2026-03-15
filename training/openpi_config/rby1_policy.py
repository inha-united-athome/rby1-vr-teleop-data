"""RBY1 bimanual robot policy transforms for OpenPI training and inference.

Dataset format (LeRobot v3):
  observation.state: [16] = right_arm(7) + left_arm(7) + right_grip(1) + left_grip(1)
  action:            [16] = same layout
  observation.images.cam_high: (480, 640, 3)
  observation.images.cam_left_wrist: (480, 640, 3)
  observation.images.cam_right_wrist: (480, 640, 3)

Model input (native 16-dim, padded to 32 by PadStatesAndActions):
  state:  [16] = right_arm(7) + left_arm(7) + right_grip(1) + left_grip(1)
  action: [16] = same layout
  images: base_0_rgb (head cam), left_wrist_0_rgb (left wrist), right_wrist_0_rgb (right wrist)
"""

import dataclasses
from typing import ClassVar

import numpy as np
from PIL import Image

from openpi import transforms
from openpi.models import model as _model


def _center_crop_and_resize(img: np.ndarray, size: int = 224) -> np.ndarray:
    """Center-crop to square, then resize to (size, size)."""
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    h, w = img.shape[:2]
    crop = min(h, w)
    y0 = (h - crop) // 2
    x0 = (w - crop) // 2
    cropped = img[y0 : y0 + crop, x0 : x0 + crop]
    pil = Image.fromarray(cropped)
    resized = pil.resize((size, size), Image.BILINEAR)
    return np.asarray(resized)


def _parse_image(img: np.ndarray) -> np.ndarray:
    """Ensure (H, W, 3) uint8."""
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    return img


@dataclasses.dataclass(frozen=True)
class RBY1Inputs(transforms.DataTransformFn):
    """Transform RBY1 dataset/inference data into model inputs.

    Handles:
      - Center crop + resize images from 640x480 to 224x224
      - Map camera names to model slots (base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb)
      - Pass through state (16-dim) and actions (16-dim) unchanged
    """

    model_type: _model.ModelType = _model.ModelType.PI05
    image_size: int = 224

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = (
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
    )

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"], dtype=np.float32)

        # --- Images: center crop -> 224x224 ---
        in_images = data.get("images", {})
        dummy = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

        # Map: cam_high -> base_0_rgb, cam_left_wrist -> left_wrist_0_rgb, cam_right_wrist -> right_wrist_0_rgb
        cam_map = {
            "base_0_rgb": "cam_high",
            "left_wrist_0_rgb": "cam_left_wrist",
            "right_wrist_0_rgb": "cam_right_wrist",
        }
        images = {}
        image_masks = {}
        for dest, src in cam_map.items():
            if src in in_images:
                images[dest] = _center_crop_and_resize(_parse_image(in_images[src]), self.image_size)
                image_masks[dest] = np.True_
            else:
                images[dest] = dummy.copy()
                image_masks[dest] = np.False_

        result = {
            "state": state,
            "image": images,
            "image_mask": image_masks,
        }

        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "prompt" in data:
            result["prompt"] = data["prompt"]

        return result


@dataclasses.dataclass(frozen=True)
class RBY1Outputs(transforms.DataTransformFn):
    """Extract first 16 dims from model's padded action output."""

    action_dim: int = 16

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"], dtype=np.float32)
        return {"actions": actions[:, : self.action_dim]}
