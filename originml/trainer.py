from .loss import mse

class Trainer:
    def __init__(self, model, optimizer, loss_fn=mse):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn

    def fit(self, loader, epochs=1):
        if epochs < 1:
            raise ValueError("epochs must be positive")
        history = []
        for _ in range(epochs):
            total, count = 0.0, 0
            for batch in loader:
                predictions, targets = [], []
                for x, y in batch:
                    outputs = self.model(x)
                    expected = y if isinstance(y, (list, tuple)) else [y]
                    if len(outputs) != len(expected):
                        raise ValueError("Target shape mismatch")
                    predictions.extend(outputs)
                    targets.extend(expected)
                self.optimizer.zero_grad()
                loss = self.loss_fn(predictions, targets)
                loss.backward()
                self.optimizer.step()
                total += loss.data * len(targets)
                count += len(targets)
            if not count:
                raise ValueError("Empty loader")
            history.append(total/count)
        return history
