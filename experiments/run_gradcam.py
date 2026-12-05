"""Step 7: Grad-CAM examples on test images (2 per class) for DenseNet-121.

Output: results/gradcam_examples.png
Top row: original image with true label. Bottom row: heatmap with prediction.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from src import config
from src.data import get_transforms, load_split
from src.gradcam import GradCAM, overlay, target_layer_for
from src.models import densenet121
from src.train import get_device


def main(per_class=2):
    device = get_device()
    model = densenet121(pretrained=False)
    model.load_state_dict(torch.load(config.WEIGHTS_DIR / "densenet.pt", map_location=device))
    model.to(device)
    cam = GradCAM(model, target_layer_for("densenet", model))
    tf = get_transforms(config.IMG_SIZE_PRETRAINED, grayscale=False)

    test = load_split(config.RESULTS_DIR / "split.csv")["test"]
    picks = []
    for label in range(config.NUM_CLASSES):
        picks += [s for s in test if s[1] == label][:per_class]

    fig, axes = plt.subplots(2, len(picks), figsize=(2.3 * len(picks), 5.6))
    for c, (path, label) in enumerate(picks):
        img = Image.open(path).convert("RGB")
        heat, pred, probs = cam(tf(img).unsqueeze(0).to(device))
        axes[0, c].imshow(img.resize((224, 224)))
        axes[0, c].set_title(f"true: {config.CLASSES[label]}", fontsize=9)
        axes[1, c].imshow(overlay(img, heat))
        axes[1, c].set_title(f"pred: {config.CLASSES[pred]} ({probs[pred]:.2f})", fontsize=9)
        for ax in axes[:, c]:
            ax.axis("off")
    fig.suptitle("Grad-CAM (DenseNet-121, last dense block) on test images", x=0.01, ha="left")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(config.RESULTS_DIR / "gradcam_examples.png", dpi=150)
    print("saved results/gradcam_examples.png")


if __name__ == "__main__":
    main()
