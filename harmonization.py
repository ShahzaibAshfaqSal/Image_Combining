"""Optional upstream ECCV Harmonizer integration; no random-weight inference."""
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_harmonizer():
    # Only trusted, operator-installed source and checkpoints are allowed.
    import torch
    source = Path(os.environ["HARMONIZER_SOURCE_DIR"]).resolve()
    checkpoint = Path(os.environ["HARMONIZER_CHECKPOINT"]).resolve()
    if not source.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError("Official Harmonizer source or checkpoint missing")
    sys.path.insert(0, str(source))
    from src import model
    network = model.Harmonizer()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network.load_state_dict(weights, strict=True)
    return network.cpu().eval()


def neural_harmonize(composite, mask):
    """Use the official demo inference contract, preserving unmasked pixels."""
    import torch
    from torchvision.transforms.functional import to_tensor
    net = load_harmonizer()
    rgb = composite.convert("RGB")
    # Bound CPU inference cost, then transfer the predicted color delta to full size.
    small = rgb.copy()
    small.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    small_mask = mask.resize(small.size, Image.Resampling.BILINEAR).point(lambda v: 255 if v >= 32 else 0)
    comp = to_tensor(small).unsqueeze(0)
    m = to_tensor(small_mask).unsqueeze(0)
    with torch.inference_mode():
        args = net.predict_arguments(comp, m)
        output = net.restore_image(comp, m, args)[-1]
    if output.shape != comp.shape or not torch.isfinite(output).all():
        raise RuntimeError("Invalid Harmonizer output")
    delta = (output.clamp(0, 1) - comp)[0].permute(1, 2, 0).numpy() * 255
    # Resize signed deltas without quantization. No changes outside the subject mask.
    delta = np.stack([np.asarray(Image.fromarray(delta[:,:,c].astype(np.float32)).resize(rgb.size, Image.Resampling.BILINEAR)) for c in range(3)], axis=2)
    rgba = np.array(composite.convert("RGBA"))
    strength = float(os.getenv("HARMONIZATION_STRENGTH", "0.8"))
    if not 0 <= strength <= 1:
        raise ValueError("HARMONIZATION_STRENGTH must be between 0 and 1")
    alpha = np.asarray(mask, dtype=np.float32)[:,:,None] / 255
    rgba[:,:,:3] = np.clip(rgba[:,:,:3].astype(np.float32) + delta * alpha * strength, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")
