def mse(predictions, targets):
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("Expected equal nonempty sequences")
    return sum((p-t)**2 for p,t in zip(predictions, targets))/len(targets)

def cross_entropy(logits, targets):
    """Mean cross entropy over flattened leading dimensions."""
    from .core import Tensor
    if logits.ndim < 1:
        raise ValueError("Expected class dimension")
    classes = logits.shape[-1]
    rows = logits.size // classes
    targets = list(targets)
    if len(targets) != rows or any(type(t) is not int or not 0 <= t < classes for t in targets):
        raise ValueError("Invalid class targets")
    logp = logits.reshape(rows, classes).log_softmax()
    return Tensor._from((), [-sum(logp._values[i*classes+t] for i,t in enumerate(targets))/rows])
