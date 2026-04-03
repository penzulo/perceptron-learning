from typing import Any
from starlette.responses import JSONResponse
from starlette.requests import Request
from starlette.routing import Route

from app.model import Perceptron
from app.utils import generate_dataset, evaluate
from app.logger import get_logger

logger = get_logger(__name__)

model = Perceptron(input_dim=2)


async def homepage(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "message": "Perceptron API running",
            "endpoints": ["/train", "/predict", "/status"],
        }
    )


async def train_model(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()

    n = int(body.get("samples", 100))
    epochs = int(body.get("epochs", 20))

    logger.info(f"Training request: samples={n}, epochs={epochs}")

    dataset = generate_dataset(n)
    split = int(0.8 * len(dataset))

    train_data = dataset[:split]
    test_data = dataset[split:]

    model.train(train_data, epochs=epochs)
    acc = evaluate(model, test_data)

    return JSONResponse({"accuracy": acc, "weights": model.weights, "bias": model.bias})


async def predict(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    x = body.get("input")

    if not x or len(x) != 2:
        return JSONResponse({"error": "Input must be 2D"}, status_code=400)

    prediction = model.predict(x)

    logger.info(f"Prediction: {x} -> {prediction}")

    return JSONResponse({"input": x, "prediction": prediction})


async def status(request: Request) -> JSONResponse:
    return JSONResponse({"weights": model.weights, "bias": model.bias})


async def evaluate_model(request: Request) -> JSONResponse:
    dataset = generate_dataset(100)
    acc = evaluate(model, dataset)

    return JSONResponse({"accuracy": acc})


routes = [
    Route("/", homepage),
    Route("/train", train_model, methods=["POST"]),
    Route("/predict", predict, methods=["POST"]),
    Route("/status", status, methods=["GET"]),
    Route("/evaluate", evaluate_model, methods=["GET"]),
]
