import unittest
from originml import Scalar

class ScalarTests(unittest.TestCase):
    def test_linear(self):
        x, w, b = Scalar(3), Scalar(2), Scalar(1)
        y = x*w+b
        y.backward()
        self.assertEqual((y.data, x.grad, w.grad, b.grad), (7, 2, 3, 1))

    def test_shared_node(self):
        x = Scalar(3)
        y = x*x+x
        y.backward()
        self.assertEqual(x.grad, 7)
        y.backward()
        self.assertEqual(x.grad, 7)

    def test_division(self):
        x = Scalar(2)
        y = 4/x-1
        y.backward()
        self.assertEqual((y.data, x.grad), (1, -1))

    def test_power(self):
        x = Scalar(3)
        (x**3).backward()
        self.assertEqual(x.grad, 27)
