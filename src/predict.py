"""Prediction pipeline used by the API (and the Grad-CAM example script).

image -> 1) autoencoder gate: is it an MRI?
         2) DenseNet-121: which class, how confident?
         3) Grad-CAM heatmap for the predicted class
"""
import json

import torch

from src import config
from src.autoencoder import DenoisingAutoencoder
from src.data import get_transforms
from src.gradcam import GradCAM, overlay, target_layer_for
from src.models import densenet121


class Predictor:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)

        # classifier
        self.model = densenet121(pretrained=False)
        self.model.load_state_dict(torch.load(config.WEIGHTS_DIR / "densenet.pt", map_location=self.device))
        self.model.to(self.device).eval()
        self.cam = GradCAM(self.model, target_layer_for("densenet", self.model))
        self.tf_rgb = get_transforms(config.IMG_SIZE_PRETRAINED, grayscale=False)

        # MRI gate (autoencoder + threshold chosen on validation data in Step 5)
        self.dae = DenoisingAutoencoder()
        self.dae.load_state_dict(torch.load(config.WEIGHTS_DIR / "autoencoder.pt", map_location=self.device))
        self.dae.to(self.device).eval()
        with open(config.RESULTS_DIR / "autoencoder.json") as f:
            self.threshold = json.load(f)["threshold"]
        self.tf_gray = get_transforms(config.IMG_SIZE_SMALL, grayscale=True)

    @torch.no_grad()
    def reconstruction_error(self, image):
        x = self.tf_gray(image.convert("L")).unsqueeze(0).to(self.device)
        return float(((self.dae(x) - x) ** 2).mean())

    def predict(self, image):
        """image: PIL image. Returns a dict (heatmap is a PIL image or None)."""
        error = self.reconstruction_error(image)
        result = {"is_mri": error <= self.threshold,
                  "reconstruction_error": error, "threshold": self.threshold}
        if not result["is_mri"]:
            return result

        x = self.tf_rgb(image.convert("RGB")).unsqueeze(0).to(self.device)
        cam, idx, probs = self.cam(x)  # needs gradients, so no torch.no_grad here
        result.update({
            "prediction": config.CLASSES[idx],
            "confidence": float(probs[idx]),
            "probabilities": {c: float(p) for c, p in zip(config.CLASSES, probs)},
            "heatmap": overlay(image, cam),
        })
        return result
