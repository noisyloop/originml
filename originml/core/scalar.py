import math

class Scalar:
    """Scalar value with reverse-mode automatic differentiation."""
    def __init__(self, data, parents=()):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._backward = lambda: None

    @staticmethod
    def _coerce(value):
        return value if isinstance(value, Scalar) else Scalar(value)

    def __add__(self, other):
        other = self._coerce(other)
        out = Scalar(self.data + other.data, (self, other))
        def backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = self._coerce(other)
        a, b = self.data, other.data
        out = Scalar(a * b, (self, other))
        def backward():
            self.grad += b * out.grad
            other.grad += a * out.grad
        out._backward = backward
        return out

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __rsub__(self, other):
        return self._coerce(other) + (-self)

    def __pow__(self, power):
        x = self.data
        out = Scalar(x ** power, (self,))
        slope = 0.0 if power == 0 else power * x ** (power - 1)
        def backward():
            self.grad += slope * out.grad
        out._backward = backward
        return out

    def __truediv__(self, other):
        return self * self._coerce(other) ** -1

    def __rtruediv__(self, other):
        return self._coerce(other) * self ** -1

    def backward(self):
        """Compute gradients from scratch for this graph."""
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in node._parents)
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            node._backward()

    def __repr__(self):
        return f"Scalar(data={self.data}, grad={self.grad})"

    def tanh(self):
        t = math.tanh(self.data)
        out = Scalar(t, (self,))
        def backward():
            self.grad += (1 - t*t) * out.grad
        out._backward = backward
        return out

    def relu(self):
        positive = self.data > 0
        out = Scalar(max(0.0, self.data), (self,))
        def backward():
            self.grad += positive * out.grad
        out._backward = backward
        return out

    def exp(self):
        value = math.exp(self.data)
        out = Scalar(value, (self,))
        def backward():
            self.grad += value * out.grad
        out._backward = backward
        return out

    def log(self):
        x = self.data
        out = Scalar(math.log(x), (self,))
        def backward():
            self.grad += out.grad / x
        out._backward = backward
        return out
