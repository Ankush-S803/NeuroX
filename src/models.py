"""The three classifiers compared in this project.

(a) MLP       : fully connected layers with sigmoid activations (baseline)
(b) SmallCNN  : small convolutional network trained from scratch
(c) DenseNet  : DenseNet-121 pretrained on ImageNet (transfer learning)

All models output raw scores ("logits") for the 4 classes.
nn.CrossEntropyLoss applies softmax internally, so no softmax layer here.
"""
import torch.nn as nn
from torchvision import models

from src import config


class MLP(nn.Module):
    """Flatten the image into one long vector, then dense layers with sigmoid.

    It ignores the 2-D structure of the image (a pixel does not know its
    neighbours), which is why it is expected to do worse than a CNN.
    """

    def __init__(self, img_size=config.IMG_SIZE_MLP, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                           # 1 x 64 x 64 -> 4096
            nn.Linear(img_size * img_size, 512),
            nn.Sigmoid(),
            nn.Linear(512, 128),
            nn.Sigmoid(),
            nn.Linear(128, num_classes),            # logits
        )

    def forward(self, x):
        return self.net(x)


def conv_block(in_ch, out_ch, use_bn):
    """Conv 3x3 -> (BatchNorm) -> ReLU -> MaxPool (halves width and height)."""
    layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers += [nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*layers)


class SmallCNN(nn.Module):
    """4 conv blocks (16 -> 32 -> 64 -> 128 filters), then a linear classifier.

    use_bn switches batch normalisation on/off (needed for Step 4).
    Input: 1 x 128 x 128 grayscale. After 4 poolings: 128 x 8 x 8.
    """

    def __init__(self, use_bn=True, in_channels=1, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 16, use_bn),
            conv_block(16, 32, use_bn),
            conv_block(32, 64, use_bn),
            conv_block(64, 128, use_bn),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)    # global average pooling: 128 x 8 x 8 -> 128
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def densenet121(pretrained=True, num_classes=config.NUM_CLASSES):
    """DenseNet-121 with ImageNet weights; only the last layer is replaced.

    The pretrained layers already detect edges, textures and shapes, so the
    model needs far less data than training from scratch (transfer learning).
    The whole network is fine-tuned with a small learning rate.
    """
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)  # 1024 -> 4
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
