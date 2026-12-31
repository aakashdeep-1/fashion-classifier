"""TinyVGG CNN and the preprocessing shared by training, API and UI."""
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image, ImageOps, ImageStat
from torch import nn
from torchvision.transforms.functional import to_tensor

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
WEIGHTS = Path(__file__).parent / "models" / "tinyvgg.pth"


def block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2))


class TinyVGG(nn.Module):
    def __init__(self, hidden: int = 10):
        super().__init__()
        self.conv_block_1 = block(1, hidden)
        self.conv_block_2 = block(hidden, hidden)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(hidden * 7 * 7, len(CLASSES)))

    def forward(self, x):
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))


def preprocess(img: Image.Image) -> torch.Tensor:
    """Match FashionMNIST: 28x28 grayscale, light item on a black background."""
    img = ImageOps.exif_transpose(img).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("L")
    if ImageStat.Stat(img).mean[0] > 127:  # light background
        img = ImageOps.invert(img)
    img = ImageOps.pad(img, (28, 28), color=0)
    return to_tensor(img).unsqueeze(0)


@lru_cache
def load_model() -> TinyVGG:
    model = TinyVGG()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()


def predict(img: Image.Image) -> dict[str, float]:
    with torch.inference_mode():
        probs = load_model()(preprocess(img)).softmax(dim=1)[0]
    return dict(zip(CLASSES, probs.tolist()))
