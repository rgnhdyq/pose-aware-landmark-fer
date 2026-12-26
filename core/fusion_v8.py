"""Five visible actions from eye-aligned pixels and normalized 68-point coordinates."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from core.action_labels import FIVE_CLASSES
from core.v8_crop import aligned_gray

MODEL_TYPE = "v8_cnn_landmarks"
MODES = ("fusion", "cnn", "landmarks")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models/deploy_v8_fusion_pout.pt"


def conv(n_in, n_out, stride=1):
    return nn.Sequential(nn.Conv2d(n_in, n_out, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(n_out), nn.ReLU(inplace=True))


class ActionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(136))
        self.register_buffer("scale", torch.ones(136))
        self.cnn = nn.Sequential(
            conv(1, 16, 2), conv(16, 24), nn.MaxPool2d(2),
            conv(24, 40), nn.MaxPool2d(2), conv(40, 48), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(.2), nn.Linear(48 * 3 * 3, 64), nn.LayerNorm(64), nn.ReLU())
        self.points = nn.Sequential(
            nn.Linear(136, 96), nn.BatchNorm1d(96), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(96, 48), nn.LayerNorm(48), nn.ReLU())
        n = len(FIVE_CLASSES)
        self.image_head = nn.Linear(64, n)
        self.point_head = nn.Linear(48, n)
        self.fused_head = nn.Sequential(nn.Dropout(.2), nn.Linear(112, 64), nn.ReLU(),
                                        nn.Linear(64, n))

    def encode_image(self, pixels):
        x = pixels.float() / 255.
        std, mean = torch.std_mean(x, dim=(2, 3), correction=0, keepdim=True)
        return self.cnn(((x - mean) / std.clamp_min(.06)).clamp(-4, 4))

    def encode_points(self, coords):
        return self.points(((coords - self.center) / self.scale).clamp(-5, 5))

    def forward(self, pixels, coords):
        im, pts = self.encode_image(pixels), self.encode_points(coords)
        return {"fusion": self.fused_head(torch.cat((im, pts), dim=1)),
                "cnn": self.image_head(im), "landmarks": self.point_head(pts)}


class FusionClassifier:
    model_type = MODEL_TYPE

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        payload = torch.load(self.model_path, map_location="cpu", weights_only=True)
        if payload.get("type") != MODEL_TYPE or payload.get("classes") != FIVE_CLASSES:
            raise ValueError("Wrong model or class ordering for v8")
        self.classes = list(FIVE_CLASSES)
        torch.set_num_threads(min(2, torch.get_num_threads()))
        self.model = ActionNet()
        self.model.load_state_dict(payload["weights"])
        self.model.eval()

    @torch.inference_mode()
    def predict_many(self, faces, frame_bgr, mode="fusion"):
        """Attach auxiliary scores for same-frame diagnostics, never the face image."""
        if mode not in MODES:
            raise ValueError(f"Unknown v8 mode {mode}")
        if not faces:
            return []
        for face in faces:
            # The paused-frame path can reuse these dictionaries between modes.
            face.pop("branch_probs", None)
        if mode != "landmarks":
            images = np.stack([aligned_gray(frame_bgr, f["landmarks_68"]) for f in faces])
            pixels = torch.from_numpy(images[:, None])
        if mode != "cnn":
            arr = np.stack([np.asarray(f["norm_vector"], np.float32).reshape(136) for f in faces])
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite landmark coordinates")
            coords = torch.from_numpy(arr)
        if mode == "cnn":
            logits = self.model.image_head(self.model.encode_image(pixels))
        elif mode == "landmarks":
            logits = self.model.point_head(self.model.encode_points(coords))
        else:
            outputs = self.model(pixels, coords)
            logits = outputs["fusion"]
            for name in ("cnn", "landmarks"):
                for face, scores in zip(faces, outputs[name].softmax(dim=1).tolist()):
                    face.setdefault("branch_probs", {})[name] = dict(zip(self.classes, scores))
        results = []
        for scores in logits.softmax(dim=1).tolist():
            best = int(np.argmax(scores))
            results.append((self.classes[best], scores[best], dict(zip(self.classes, scores))))
        return results
