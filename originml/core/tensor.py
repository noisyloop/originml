from itertools import product
from math import prod
from .scalar import Scalar

def _flatten(data):
    if isinstance(data, (list, tuple)):
        if not data:
            raise ValueError("Empty dimensions are not supported")
        children = [_flatten(v) for v in data]
        shape = children[0][0]
        if any(s != shape for s, _ in children):
            raise ValueError("Ragged tensor")
        return (len(data),) + shape, [v for _, items in children for v in items]
    return (), [Scalar._coerce(data)]

def _indices(shape):
    return product(*(range(d) for d in shape))

def _offset(index, shape):
    offset = 0
    for i, d in zip(index, shape):
        offset = offset*d+i
    return offset

def _broadcast(a, b):
    result = []
    for i in range(1, max(len(a), len(b))+1):
        x = a[-i] if i <= len(a) else 1
        y = b[-i] if i <= len(b) else 1
        if x != y and x != 1 and y != 1:
            raise ValueError("Incompatible broadcast shapes")
        result.append(max(x,y))
    return tuple(reversed(result))

class Tensor:
    """Dense row-major tensor backed by differentiable Scalar objects."""
    def __init__(self, data):
        self.shape, self._values = _flatten(data)

    @classmethod
    def _from(cls, shape, values):
        obj = cls.__new__(cls)
        obj.shape, obj._values = tuple(shape), list(values)
        return obj

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return len(self._values)

    def _nested(self, attr):
        def build(shape, offset):
            if not shape:
                return getattr(self._values[offset], attr)
            stride = prod(shape[1:])
            return [build(shape[1:], offset+i*stride) for i in range(shape[0])]
        return build(self.shape, 0)

    @property
    def data(self):
        return self._nested("data")

    @property
    def grad(self):
        return self._nested("grad")

    def parameters(self):
        return list(dict.fromkeys(self._values))

    def __getitem__(self, index):
        if not isinstance(index, tuple):
            index = (index,)
        if len(index) > self.ndim:
            raise IndexError("Too many indices")
        normalized = []
        for i, d in zip(index, self.shape):
            if not isinstance(i, int):
                raise TypeError("Only integer indexing is supported")
            if i < 0:
                i += d
            if not 0 <= i < d:
                raise IndexError("Index out of range")
            normalized.append(i)
        shape = self.shape[len(index):]
        start = _offset(normalized, self.shape)*prod(shape)
        return self._from(shape, self._values[start:start+prod(shape)])

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple,list)):
            shape = tuple(shape[0])
        if any(type(d) is not int or d <= 0 for d in shape) or prod(shape) != self.size:
            raise ValueError("Invalid reshape")
        return self._from(shape, self._values)

    def transpose(self, axes=None):
        axes = tuple(reversed(range(self.ndim))) if axes is None else tuple(axes)
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError("Invalid permutation")
        shape = tuple(self.shape[i] for i in axes)
        values = []
        for idx in _indices(shape):
            original = [0]*self.ndim
            for axis, i in zip(axes, idx):
                original[axis] = i
            values.append(self._values[_offset(original, self.shape)])
        return self._from(shape, values)

    @property
    def T(self):
        return self.transpose()

    def _binary(self, other, op):
        other = other if isinstance(other, Tensor) else Tensor(other)
        shape = _broadcast(self.shape, other.shape)
        def value(t, idx):
            sub = idx[len(shape)-t.ndim:]
            sub = tuple(0 if d == 1 else i for i,d in zip(sub,t.shape))
            return t._values[_offset(sub,t.shape)]
        return self._from(shape, (op(value(self,i),value(other,i)) for i in _indices(shape)))

    def __add__(self, other):
        return self._binary(other, lambda a,b:a+b)
    __radd__ = __add__

    def __mul__(self, other):
        return self._binary(other, lambda a,b:a*b)
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self._binary(other, lambda a,b:a-b)

    def __rsub__(self, other):
        return self._binary(other, lambda a,b:b-a)

    def __truediv__(self, other):
        return self._binary(other, lambda a,b:a/b)

    def __rtruediv__(self, other):
        return self._binary(other, lambda a,b:b/a)

    def __pow__(self, power):
        return self._from(self.shape, (v**power for v in self._values))

    def relu(self):
        return self._from(self.shape, (v.relu() for v in self._values))

    def tanh(self):
        return self._from(self.shape, (v.tanh() for v in self._values))

    def _axis(self, axis):
        if not isinstance(axis, int) or not -self.ndim <= axis < self.ndim:
            raise ValueError("Invalid axis")
        return axis % self.ndim

    def _reduce(self, axis, keepdims, fn):
        if axis is None:
            shape = (1,)*self.ndim if keepdims else ()
            return self._from(shape, [fn(self._values)])
        axis = self._axis(axis)
        shape = self.shape[:axis]+self.shape[axis+1:]
        values = []
        for idx in _indices(shape):
            values.append(fn([self._values[_offset(idx[:axis]+(j,)+idx[axis:], self.shape)]
                              for j in range(self.shape[axis])]))
        if keepdims:
            shape = shape[:axis]+(1,)+shape[axis:]
        return self._from(shape, values)

    def sum(self, axis=None, keepdims=False):
        return self._reduce(axis, keepdims, sum)

    def mean(self, axis=None, keepdims=False):
        return self._reduce(axis, keepdims, lambda v: sum(v)/len(v))

    def exp(self):
        return self._from(self.shape, (v.exp() for v in self._values))

    def log(self):
        return self._from(self.shape, (v.log() for v in self._values))

    def log_softmax(self, axis=-1):
        axis = self._axis(axis)
        maximum = self._reduce(axis, True, lambda v: Scalar(max(x.data for x in v)))
        shifted = self - maximum
        return shifted - shifted.exp().sum(axis, True).log()

    def softmax(self, axis=-1):
        return self.log_softmax(axis).exp()

    def item(self):
        if self.size != 1:
            raise ValueError("Expected one element")
        return self._values[0].data

    def backward(self, gradient=None):
        if gradient is None:
            if self.size != 1:
                raise ValueError("Non-scalar output requires a gradient")
            self._values[0].backward()
        else:
            g = gradient if isinstance(gradient, Tensor) else Tensor(gradient)
            if g.shape != self.shape:
                raise ValueError("Gradient shape mismatch")
            sum(v*w.data for v,w in zip(self._values,g._values)).backward()

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if self.ndim < 2 or other.ndim < 2 or self.shape[-1] != other.shape[-2]:
            raise ValueError("Expected compatible matrices")
        m,k = self.shape[-2:]
        _,n = other.shape[-2:]
        batch = _broadcast(self.shape[:-2], other.shape[:-2])
        def at(t, idx, i, j):
            dims = t.shape[:-2]
            sub = idx[len(batch)-len(dims):]
            sub = tuple(0 if d == 1 else v for v,d in zip(sub,dims))
            return t._values[_offset(sub+(i,j), t.shape)]
        return self._from(batch+(m,n), (
            sum(at(self,idx,i,p)*at(other,idx,p,j) for p in range(k))
            for idx in _indices(batch) for i in range(m) for j in range(n)))

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data={self.data})"

    def gelu(self):
        """Tanh approximation of Gaussian error linear unit."""
        return 0.5*self*(1+(0.7978845608028654*(self+0.044715*self**3)).tanh())
