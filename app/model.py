import random
from app.schemas import Vector, Dataset
from app.logger import get_logger

logger = get_logger(__name__)


class Perceptron:
    def __init__(self, input_dim: int, lr: float = 0.1) -> None:
        self.weights: Vector = [random.uniform(-1, 1) for _ in range(input_dim)]
        self.bias: float = random.uniform(-1, 1)
        self.lr: float = lr

        logger.info(f"Initialized model with weights={self.weights}, bias={self.bias}")

    def predict(self, x: Vector) -> int:
        activation = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return 1 if activation >= 0 else 0

    def train(self, data: Dataset, epochs: int = 20) -> None:
        logger.info("Training started")

        for epoch in range(epochs):
            total_error = 0

            for x, y in data:
                y_pred = self.predict(x)
                error = y - y_pred
                total_error += abs(error)

                for i in range(len(self.weights)):
                    self.weights[i] += self.lr * error * x[i]
                self.bias += self.lr * error

            logger.info(f"Epoch {epoch + 1}/{epochs} - Error: {total_error}")

        logger.info("Training finished")
