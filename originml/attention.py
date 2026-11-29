"""Differentiable attention using OriginML tensors."""
import math
import random
from .core import Tensor, Scalar
from .tensor_nn import Linear

def scaled_dot_product_attention(query, key, value, causal=False, return_weights=False):
    if min(query.ndim, key.ndim, value.ndim) < 2:
        raise ValueError("Expected tensors of rank two or higher")
    if query.shape[-1] != key.shape[-1] or key.shape[-2] != value.shape[-2]:
        raise ValueError("Incompatible attention dimensions")
    qlen, klen = query.shape[-2], key.shape[-2]
    if causal and qlen != klen:
        raise ValueError("Causal attention requires equal sequence lengths")
    axes = list(range(key.ndim))
    axes[-2], axes[-1] = axes[-1], axes[-2]
    scores = (query @ key.transpose(axes)) / math.sqrt(query.shape[-1])
    if causal:
        # Normalize only visible scores, so masked entries have exactly zero weight.
        weights = []
        for start in range(0, scores.size, klen):
            visible = start // klen % qlen + 1
            row = scores._values[start:start+visible]
            peak = max(s.data for s in row)
            exps = [(s-peak).exp() for s in row]
            total = sum(exps)
            weights.extend([e/total for e in exps])
            weights.extend(Scalar(0) for _ in range(klen-visible))
        weights = Tensor._from(scores.shape, weights)
    else:
        weights = scores.softmax(-1)
    output = weights @ value
    return (output, weights) if return_weights else output

class MultiHeadAttention:
    def __init__(self, dimensions, heads=1, causal=True, rng=None):
        if type(dimensions) is not int or type(heads) is not int or min(dimensions,heads)<1 or dimensions%heads:
            raise ValueError("Dimensions must be divisible by heads")
        self.dimensions, self.heads = dimensions, heads
        self.head_dim = dimensions//heads
        self.causal = causal
        rng = rng or random.Random()
        self.query = Linear(dimensions,dimensions,rng)
        self.key = Linear(dimensions,dimensions,rng)
        self.value = Linear(dimensions,dimensions,rng)
        self.output = Linear(dimensions,dimensions,rng)

    def __call__(self, x, return_weights=False):
        if x.ndim not in (2,3) or x.shape[-1] != self.dimensions:
            raise ValueError("Expected (time, features) or (batch, time, features)")
        unbatched = x.ndim == 2
        if unbatched:
            x = x.reshape(1,*x.shape)
        b,t,d = x.shape
        def split(layer):
            return layer(x).reshape(b,t,self.heads,self.head_dim).transpose((0,2,1,3))
        context, weights = scaled_dot_product_attention(split(self.query),split(self.key),split(self.value),self.causal,True)
        result = self.output(context.transpose((0,2,1,3)).reshape(b,t,d))
        if unbatched:
            result = result.reshape(t,d)
            weights = weights.reshape(self.heads,t,t)
        return (result,weights) if return_weights else result

    def parameters(self):
        return [p for layer in (self.query,self.key,self.value,self.output) for p in layer.parameters()]
