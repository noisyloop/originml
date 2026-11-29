import math
import random
from .core import Tensor, Scalar

def uniform(shape, low=-1.0, high=1.0, rng=None):
    shape = tuple(shape)
    if any(type(d) is not int or d < 1 for d in shape):
        raise ValueError("Invalid shape")
    rng = rng or random.Random()
    return Tensor._from(shape, (Scalar(rng.uniform(low, high)) for _ in range(math.prod(shape))))

class Linear:
    def __init__(self, inputs, outputs, rng=None):
        if inputs < 1 or outputs < 1:
            raise ValueError("Invalid dimensions")
        bound = math.sqrt(6/(inputs+outputs))
        self.weight = uniform((inputs, outputs), -bound, bound, rng)
        self.bias = Tensor([0.0]*outputs)

    def __call__(self, x):
        if x.ndim == 1:
            return (x.reshape(1,x.size) @ self.weight + self.bias).reshape(self.bias.size)
        return x @ self.weight + self.bias

    def parameters(self):
        return self.weight.parameters()+self.bias.parameters()

class LayerNorm:
    def __init__(self, features, eps=1e-5):
        if features < 1 or eps <= 0:
            raise ValueError("Invalid normalization settings")
        self.weight = Tensor([1.0]*features)
        self.bias = Tensor([0.0]*features)
        self.eps = eps

    def __call__(self, x):
        if not x.ndim or x.shape[-1] != self.weight.size:
            raise ValueError("Invalid feature dimension")
        centered = x-x.mean(-1, True)
        variance = (centered**2).mean(-1, True)
        return centered/(variance+self.eps)**0.5*self.weight+self.bias

    def parameters(self):
        return self.weight.parameters()+self.bias.parameters()

class Embedding:
    def __init__(self, vocab_size, dimensions, rng=None):
        if type(vocab_size) is not int or type(dimensions) is not int or min(vocab_size, dimensions) < 1:
            raise ValueError("Invalid embedding dimensions")
        self.vocab_size, self.dimensions = vocab_size, dimensions
        self.weight = uniform((vocab_size, dimensions), -0.1, 0.1, rng)

    def __call__(self, ids):
        def gather(value):
            if isinstance(value, (list, tuple)):
                return [gather(v) for v in value]
            if type(value) is not int or not 0 <= value < self.vocab_size:
                raise ValueError("Invalid embedding ID")
            start = value*self.dimensions
            return self.weight._values[start:start+self.dimensions]
        return Tensor(gather(ids))

    def parameters(self):
        return self.weight.parameters()

class PositionalEmbedding(Embedding):
    def __call__(self, length, offset=0):
        if type(length) is not int or type(offset) is not int or length < 1 or offset < 0 or offset+length > self.vocab_size:
            raise ValueError("Invalid position range")
        return super().__call__(list(range(offset,offset+length)))
