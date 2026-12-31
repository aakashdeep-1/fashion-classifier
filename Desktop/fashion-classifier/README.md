# Fashion Item Classifier

Image classification served end to end: **PyTorch** model → **FastAPI** service → **Streamlit** UI, run with **Docker Compose**.

<!-- Add a screenshot or GIF here: ![demo](demo.gif) -->

## Results (FashionMNIST test set, 3 epochs)
| Model | Accuracy |
|---|---|
| Linear baseline | 83.4% |
| Linear + ReLU | 74.8% |
| **TinyVGG CNN (served)** | **88.4%** |

Adding ReLU alone made the dense model worse in this short run; convolutions gave the real gain.

## Run with Docker
    docker compose up --build

UI: http://localhost:8501 · API docs: http://localhost:8000/docs

## Retrain
    pip install -r requirements.txt
    python train.py

## Limitations
Trained on 28×28 centred grayscale images, so busy real-world photos are often misclassified.

## Credits
Model experiments follow the computer vision chapter of [learnpytorch.io](https://www.learnpytorch.io/). The API, UI and containerisation turn them into an application.
