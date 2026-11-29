import unittest
from originml import Scalar
from originml.nn import MLP
from examples.xor import train

class NeuralTests(unittest.TestCase):
    def test_activations(self):
        x = Scalar(0)
        x.tanh().backward()
        self.assertEqual(x.grad, 1)
        x = Scalar(-2)
        x.relu().backward()
        self.assertEqual(x.grad, 0)

    def test_parameter_count(self):
        self.assertEqual(len(MLP(2, [4,1]).parameters()), 17)

    def test_xor(self):
        model = train()
        for x, y in zip([[0,0],[0,1],[1,0],[1,1]], [0,1,1,0]):
            self.assertAlmostEqual(model(x)[0].data, y, delta=0.1)
