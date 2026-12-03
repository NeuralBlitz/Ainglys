from collections.abc import Mapping
import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from acca import CoreModule


class MLEngine:
    def __init__(
        self, input_dim: int = 128, hidden_dim: int = 256, output_dim: int = 10
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CoreModule(input_dim, hidden_dim, output_dim).to(self.device)
        self.is_trained = False

    def train(
        self, X: torch.Tensor, y: torch.Tensor, epochs: int = 10, learning_rate: float = 0.001
    ) -> Dict[str, float]:
        X, y = X.to(self.device), y.to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        losses = []
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            outputs = self.model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        self.is_trained = True
        return {"final_loss": losses[-1], "epochs": epochs}

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(X.to(self.device))

    def evaluate(self, X: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        if X.ndim != 2 or y.ndim != 1 or not X.shape[0] or X.shape[0] != y.shape[0]:
            raise ValueError("Evaluation requires aligned nonempty samples and labels")
        if y.dtype != torch.long or not X.is_floating_point() or not torch.isfinite(X).all().item():
            raise ValueError("Evaluation requires finite features and integer labels")
        self.model.eval()
        with torch.no_grad():
            outputs = self.predict(X)
            if outputs.ndim != 2 or outputs.shape[0] != y.shape[0] or not torch.isfinite(outputs).all().item():
                raise ValueError("Invalid classification outputs")
            if y.min().item() < 0 or y.max().item() >= outputs.shape[1]:
                raise ValueError("Evaluation labels outside class range")
            _, predicted = torch.max(outputs, 1)
            accuracy = (predicted == y.to(self.device)).sum().item() / y.size(0)
        return {"accuracy": accuracy}

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        state = torch.load(path, map_location=self.device, weights_only=True)
        expected = self.model.state_dict()
        if not isinstance(state, Mapping) or set(state) != set(expected):
            raise ValueError("Model state keys do not match architecture")
        # Validate all tensors before mutating the active model.
        for name, target in expected.items():
            value = state[name]
            if (type(value) is not torch.Tensor or value.shape != target.shape
                    or value.dtype != target.dtype or value.layout != torch.strided):
                raise ValueError("Model state tensor does not match architecture")
            if not torch.isfinite(value).all().item():
                raise ValueError("Model state contains nonfinite values")
        self.model.load_state_dict(state, strict=True)
        self.is_trained = True
