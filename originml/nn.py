import random
from .core import Scalar

class Neuron:
    def __init__(self, inputs, activation="tanh", rng=None):
        if inputs < 1 or activation not in ("tanh", "relu", "linear"):
            raise ValueError("Invalid neuron configuration")
        rng = rng or random.Random()
        self.weights = [Scalar(rng.uniform(-1, 1)) for _ in range(inputs)]
        self.bias = Scalar(0)
        self.activation = activation

    def __call__(self, x):
        if len(x) != len(self.weights):
            raise ValueError("Incorrect input size")
        z = sum(w*v for w, v in zip(self.weights, x)) + self.bias
        return z if self.activation == "linear" else getattr(z, self.activation)()

    def parameters(self):
        return self.weights + [self.bias]

class Layer:
    def __init__(self, inputs, outputs, activation="tanh", rng=None):
        if outputs < 1:
            raise ValueError("Layer must have at least one output")
        self.neurons = [Neuron(inputs, activation, rng) for _ in range(outputs)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, inputs, sizes, seed=None):
        if not sizes:
            raise ValueError("At least one layer is required")
        rng = random.Random(seed)
        self.layers = []
        for i, size in enumerate(sizes):
            self.layers.append(Layer(inputs, size, "linear" if i == len(sizes)-1 else "tanh", rng))
            inputs = size

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
