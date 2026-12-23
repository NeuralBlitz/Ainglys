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
        import math
        if type(epochs) is not int or epochs < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Invalid training parameters")
        if X.ndim != 2 or y.ndim != 1 or not X.shape[0] or X.shape[0] != y.shape[0]:
            raise ValueError("Training requires aligned nonempty features and labels")
        if not X.is_floating_point() or not torch.isfinite(X).all().item() or y.dtype != torch.long:
            raise ValueError("Training requires finite floating features and integer class labels")
        X, y = X.to(self.device), y.to(self.device)
        self.is_trained = False
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        losses = []
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            outputs = self.model(X)
            loss = criterion(outputs, y)
            if not torch.isfinite(loss).item():
                raise ValueError("Training produced nonfinite loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in self.model.parameters()):
                raise ValueError("Training produced nonfinite gradients")
            optimizer.step()
            losses.append(loss.item())

        if any(not torch.isfinite(p).all().item() for p in self.model.parameters()):
            raise ValueError("Training produced nonfinite parameters")
        self.is_trained = True
        return {"final_loss": losses[-1], "epochs": epochs}

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(X.to(self.device))

    def evaluate(self, X: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        self.model.eval()
        with torch.no_grad():
            outputs = self.predict(X)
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
