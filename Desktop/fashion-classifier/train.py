import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import WEIGHTS, TinyVGG


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    train, test = (DataLoader(
        datasets.FashionMNIST("data", train=t, download=True, transform=transforms.ToTensor()),
        batch_size=32, shuffle=t) for t in (True, False))
    model, loss_fn = TinyVGG().to(device), nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(3):
        model.train()
        for X, y in train:
            loss = loss_fn(model(X.to(device)), y.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            correct = sum((model(X.to(device)).argmax(1).cpu() == y).sum().item() for X, y in test)
        print(f"epoch {epoch + 1}: test accuracy {correct / len(test.dataset):.2%}")

    WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS)
    print(f"saved {WEIGHTS}")


if __name__ == "__main__":
    main()
