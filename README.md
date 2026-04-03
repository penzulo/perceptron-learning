# Async Perceptron API (Starlette)

A minimal yet production-style **Neural Network API** built using a **Perceptron Learning Model** and deployed via an **async Starlette application**.
This project demonstrates how a simple machine learning model can be structured trained, and exposed as a real-world API service.

---

## Features
- Perceptron (single-layer neural network)
- Synthetic dataset generation (no external dependencies)
- Async API using Starlette
- Training + Evaluation endpoints
- Real-time prediction endpoint
- Structured logging
- Modular project architecture

---

## Project Structure
```text
├── app/
│ ├── main.py # Starlette app
│ ├── routes.py # API endpoints
│ ├── model.py # Perceptron implementation
│ ├── utils.py # Dataset + evaluation logic
│ ├── schemas.py # Type definitions
│ └── logger.py # Logging config
│
└── main.py # Entry point
```

---

## Installation

```bash
git clone git@github.com:penzulo/perceptron-learning.git
cd perceptron-learning
uv sync
uv run main.py
```

## API Endpoints

| Endpoint    | Method | Description                   |
| ----------- | ------ | ----------------------------- |
| `/`         |  GET   | Health Check                  |
| `/train`    |  POST  | Train the perceptron model    |
| `/predict`  |  POST  | Make Predictions              |
| `/status`   |  GET   | View current model parameters |
| `/evaluate` |  GET   | Evaluate model accuracy       |


## How to use?
### 1. Check API is running
**cURL**
```bash
curl http://localhost:8000/
```

**NuShell**
```nu
http get http://localhost:8000/
```

### 2. Train the model
**cURL**
```bash
curl -X POST http://localhost:8000/train \
-H "Content-Type: application/json" \
-d '{"samples": 100, "epochs": 25}'
```

**NuShell**
```nu
http post --content-type application/json http://localhost:8000/train {samples: 100, epochs: 25}
```

**Response:**
```json
{
  "accuracy": 0.75,
  "weights": [
    0.8953797924241574,
    1.387450391732548
  ],
  "bias": -13.264532985668483
}
```

### 3. Check Model Status
**cURL**
```bash
curl http://localhost:8000/status
```

**NuShell**
```nu
http get http://localhost:8000/status
```

### 4. Evaluate Model Performance
**cURL**
```bash
curl http://localhost:8000/evaluate
```

**NuShell**
```nu
http get http://localhost:8000/evaluate
```

**Response:**
```json
{
  "accuracy": 0.9
}
```

### 5. Make a Prediction
**cURL**
```bash
curl -X POST http://localhost:8000/predict \
-H "Content-Type: application/json" \
-d '{"input": [5, 7]}'
```

**NuShell**
```nu
http post --content-type application/json http://localhost:8000/predict {input: [5, 7]}
```

**Response:**
```json
{
  "input": [5, 7],
  "prediction": 1
}
```

## How it Works
The Perceptron is a **binary classifier** that learns a linear decision boundary.

#### Decision Formula:
![equation](https://latex.codecogs.com/png.latex?y%20=%20w_1x_1%20+%20w_2x_2%20+%20b)

#### Learning Rule:
![weight update](https://latex.codecogs.com/png.latex?weight%20%2B%3D%20%5Calpha%20%5Ccdot%20error%20%5Ccdot%20input)
![bias update](https://latex.codecogs.com/png.latex?bias%20%2B%3D%20%5Calpha%20%5Ccdot%20error)

## Dataset
- Randomly generated 2D points.
- Classification rule:
```text
x1 + x2 > 10 → Class 1
else → Class 0
```

This ensures the data is **linearly separable**, making it ideal for a perceptron.

## Logging
The application uses structured logging to track:
- Model initialization
- Training process (epoch-wise error)
- Predictions
- API activity


## Why this Project?
This project shows:
- How ML models can be **served via APIs**
- Clean backend architecture
- Async programming in Python
- Real-world deployment mindset

## Author
Built as a quick yet structured neural networks project demonstrating both ML fundamentals and backend engineering.
