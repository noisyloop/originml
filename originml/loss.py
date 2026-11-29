def mse(predictions, targets):
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("Expected equal nonempty sequences")
    return sum((p-t)**2 for p,t in zip(predictions, targets))/len(targets)
