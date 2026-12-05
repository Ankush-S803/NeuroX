"""Grad-CAM: which parts of the image made the model choose its class?

Steps:
1. Forward pass; keep the feature maps A (shape K x h x w) of the last conv layer.
2. Backward pass from the score of the chosen class; keep the gradients dScore/dA.
3. Weight of each feature map = average of its gradient over all positions.
4. Heatmap = ReLU( sum_k weight_k * A_k )   (ReLU keeps only positive evidence)
5. Upsample the small heatmap to the image size and scale it to [0, 1].
"""
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        # forward hook: runs every time target_layer produces an output
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        # tensor hook: runs during backward and gives the gradient of this output
        output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, x, class_idx=None):
        """x: one image tensor (1 x C x H x W). Returns (heatmap HxW in [0,1], class, probs)."""
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0]
        if class_idx is None:
            class_idx = int(probs.argmax())
        self.model.zero_grad()
        logits[0, class_idx].backward()            # gradient of the chosen class score

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)        # step 3: (1, K, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # step 4
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)  # step 5
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, probs.detach().cpu().numpy()


def target_layer_for(model_name, model):
    """The last convolutional block of each model."""
    if model_name == "densenet":
        return model.features.denseblock4
    if model_name == "cnn":
        return model.features[-1]
    raise ValueError("Grad-CAM needs a convolutional model (not the MLP)")


def overlay(image, cam, alpha=0.45):
    """Blend the heatmap (inferno colour map) on top of the original image."""
    image = image.convert("RGB").resize((cam.shape[1], cam.shape[0]))
    heat = matplotlib.colormaps["inferno"](cam)[..., :3]           # HxWx3 in [0,1]
    blended = (1 - alpha) * np.asarray(image) / 255.0 + alpha * heat
    return Image.fromarray((blended * 255).astype(np.uint8))
