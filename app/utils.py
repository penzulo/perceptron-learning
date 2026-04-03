import random
from app.schemas import Dataset
from app.model import Perceptron


def generate_dataset(n: int = 100) -> Dataset:
    data: Dataset = []

    for _ in range(n):
        x1 = random.uniform(0, 10)
        x2 = random.uniform(0, 10)
        label = 1 if (x1 + x2) > 10 else 0
        data.append(([x1, x2], label))

    return data


def evaluate(model: Perceptron, data: Dataset) -> float:
    correct = sum(1 for x, y in data if model.predict(x) == y)
    return correct / len(data)
