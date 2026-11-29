import unittest
from originml import Tensor

class TensorTests(unittest.TestCase):
    def test_shape_index(self):
        x = Tensor([[[1,2],[3,4]],[[5,6],[7,8]]])
        self.assertEqual(x.shape, (2,2,2))
        self.assertEqual(x[-1,0].data, [5,6])
        self.assertEqual(x[1,1,1].item(), 8)

    def test_reshape_transpose(self):
        x = Tensor([[1,2,3],[4,5,6]])
        self.assertEqual(x.T.data, [[1,4],[2,5],[3,6]])
        self.assertEqual(x.reshape(3,2).data, [[1,2],[3,4],[5,6]])
        x.T.sum().backward()
        self.assertEqual(x.grad, [[1,1,1],[1,1,1]])

    def test_broadcast_grad(self):
        x = Tensor([[1,2],[3,4]])
        b = Tensor([10,20])
        y = x+b
        self.assertEqual(y.data, [[11,22],[13,24]])
        y.sum().backward()
        self.assertEqual(b.grad, [2,2])
        self.assertEqual(x.grad, [[1,1],[1,1]])

    def test_matmul(self):
        a = Tensor([[1,2],[3,4]])
        b = Tensor([[5],[6]])
        c = a@b
        self.assertEqual(c.data, [[17],[39]])
        c.sum().backward()
        self.assertEqual(a.grad, [[5,6],[5,6]])
        self.assertEqual(b.grad, [[4],[6]])

    def test_seeded_backward(self):
        x = Tensor([2,3])
        (x**2).backward([1,2])
        self.assertEqual(x.grad, [4,12])

    def test_errors(self):
        with self.assertRaises(ValueError):
            Tensor([[1],[2,3]])
        with self.assertRaises(ValueError):
            Tensor([1,2])+Tensor([1,2,3])
        with self.assertRaises(ValueError):
            Tensor([1,2]).backward()
        with self.assertRaises(ValueError):
            Tensor([1,2]).reshape(3)
