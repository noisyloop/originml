import math

class SGD:
    def __init__(self, parameters, lr=0.01):
        if lr <= 0:
            raise ValueError("Learning rate must be positive")
        self.parameters = list(dict.fromkeys(parameters))
        self.lr = lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0

    def step(self):
        for p in self.parameters:
            p.data -= self.lr*p.grad

class Adam(SGD):
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(parameters, lr)
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1 and eps > 0):
            raise ValueError("Invalid Adam settings")
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [0.0]*len(self.parameters)
        self.v = [0.0]*len(self.parameters)
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            g = p.grad
            self.m[i] = self.beta1*self.m[i] + (1-self.beta1)*g
            self.v[i] = self.beta2*self.v[i] + (1-self.beta2)*g*g
            m = self.m[i]/(1-self.beta1**self.t)
            v = self.v[i]/(1-self.beta2**self.t)
            p.data -= self.lr*m/(math.sqrt(v)+self.eps)
