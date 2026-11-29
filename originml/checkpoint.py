import json
import math
from pathlib import Path

def _architecture(model):
    return [[len(n.weights), n.activation] for layer in model.layers for n in layer.neurons], [len(layer.neurons) for layer in model.layers]

def save_checkpoint(model, path):
    architecture, sizes = _architecture(model)
    payload = {"format": 1, "architecture": architecture, "sizes": sizes,
               "parameters": [p.data for p in model.parameters()]}
    Path(path).write_text(json.dumps(payload, allow_nan=False, indent=2), encoding="utf-8")

def load_checkpoint(model, path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    architecture, sizes = _architecture(model)
    params = model.parameters()
    values = payload["parameters"]
    if (payload.get("format") != 1 or payload.get("architecture") != architecture
            or payload.get("sizes") != sizes or len(values) != len(params)):
        raise ValueError("Incompatible checkpoint")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("Invalid parameter values")
    for p, v in zip(params, values):
        p.data = float(v)
        p.grad = 0.0
    return model
