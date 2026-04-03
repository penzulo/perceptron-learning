import random
import logging
import matplotlib.pyplot as plt


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


Vector = list[float]
Dataset = list[tuple[Vector, int]]


class Perceptron:
    def __init__(self, input_dim: int, lr: float = 0.1) -> None:
        self.weights: Vector = [random.uniform(-1, 1) for _ in range(input_dim)]
        self.bias: float = random.uniform(-1, 1)
        self.lr: float = lr

        logger.info(
            f"Initialized Perceptron with weights={self.weights} bias={self.bias}"
        )

    def predict(self, x: Vector) -> int:
        activation: float = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return 1 if activation >= 0 else 0

    def train(self, data: Dataset, epochs: int = 20) -> None:
        logger.info("Starting training...")

        for epoch in range(epochs):
            total_error = 0

            for x, y in data:
                y_pred = self.predict(x)
                error = y - y_pred
                total_error += abs(error)

                # Update rule
                for i in range(len(self.weights)):
                    self.weights[i] += self.lr * error * x[i]
                self.bias += self.lr * error

            logger.info(f"Epoch {epoch + 1}/{epochs} - Total Error: {total_error}")

        logger.info("Training complete.")
        logger.info(f"Final weights: {self.weights}")
        logger.info(f"Final bias: {self.bias}")

    def evaluate(self, data: Dataset) -> float:
        logger.info("Evaluating model...")
        correct = sum(1 for x, y in data if self.predict(x) == y)
        accuracy = correct / len(data)

        logger.info(f"Evaluation complete. Accuracy: {accuracy:.4f}")
        return accuracy


def generate_dataset(n: int = 50) -> Dataset:
    logger.info(f"Generating dataset with {n} samples...")

    data: Dataset = []
    for _ in range(n):
        x1 = random.uniform(0, 10)
        x2 = random.uniform(0, 10)

        label = 1 if (x1 + x2) > 10 else 0
        data.append(([x1, x2], label))

    logger.info("Dataset generation complete.")
    return data


def split_dataset(data: Dataset, ratio: float = 0.8) -> tuple[Dataset, Dataset]:
    logger.info("Splitting dataset...")

    random.shuffle(data)
    split_idx = int(len(data) * ratio)

    train, test = data[:split_idx], data[split_idx:]
    logger.info(f"Training samples: {len(train)}, Testing samples: {len(test)}")

    return train, test


def plot_data_and_boundary(model: Perceptron, data: Dataset) -> None:
    logger.info("Plotting data and decision boundary...")

    x0 = [x[0][0] for x in data if x[1] == 0]
    y0 = [x[0][1] for x in data if x[1] == 0]

    x1 = [x[0][0] for x in data if x[1] == 1]
    y1 = [x[0][1] for x in data if x[1] == 1]

    plt.scatter(x0, y0, color="red", label="Class 0")
    plt.scatter(x1, y1, color="blue", label="Class 1")

    if model.weights[1] != 0:
        x_vals = [0, 10]
        y_vals = [
            -(model.weights[0] * x + model.bias) / model.weights[1] for x in x_vals
        ]
        plt.plot(x_vals, y_vals, "k--", label="Decision Boundary")

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Perceptron Classification")
    plt.legend()
    plt.show()

    logger.info("Plot displayed.")


def main() -> None:
    logger.info("Starting Perceptron project...")

    dataset = generate_dataset(100)
    train_data, test_data = split_dataset(dataset)

    model = Perceptron(input_dim=2, lr=0.1)

    model.train(train_data, epochs=25)

    accuracy = model.evaluate(test_data)
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    plot_data_and_boundary(model, dataset)

    logger.info("Project execution complete.")


if __name__ == "__main__":
    main()
