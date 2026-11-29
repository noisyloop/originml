import unittest
from originml import Tensor
from originml.tensor_nn import Linear, LayerNorm
from originml.loss import cross_entropy

class AdvancedTensorTests(unittest.TestCase):
    def test_reductions(self):
        x = Tensor([[1,2],[3,4]])
        self.assertEqual(x.sum(0).data,[4,6])
        self.assertEqual(x.mean(-1,True).data,[[1.5],[3.5]])
        x.mean(0).sum().backward()
        self.assertEqual(x.grad,[[0.5,0.5],[0.5,0.5]])

    def test_batched_matmul(self):
        a = Tensor([[[1,2]],[[3,4]]])
        b = Tensor([[5],[6]])
        c = a@b
        self.assertEqual(c.data,[[[17]],[[39]]])
        c.sum().backward()
        self.assertEqual(b.grad,[[4],[6]])

    def test_softmax(self):
        x = Tensor([[1000,1000],[1,2]])
        p = x.softmax()
        self.assertEqual(p.data[0],[0.5,0.5])
        self.assertAlmostEqual(sum(p.data[1]),1)
        p.sum().backward()
        for row in x.grad:
            for v in row:
                self.assertAlmostEqual(v,0)

    def test_cross_entropy(self):
        x = Tensor([[0,0]])
        loss = cross_entropy(x,[1])
        loss.backward()
        self.assertAlmostEqual(loss.item(),0.69314718056)
        self.assertEqual(x.grad,[[0.5,-0.5]])

    def test_linear_norm(self):
        layer = Linear(2,3)
        self.assertEqual(layer(Tensor([1,2])).shape,(3,))
        self.assertEqual(len(layer.parameters()),9)
        norm = LayerNorm(2)
        x = norm(Tensor([[1,3]]))
        self.assertAlmostEqual(x.mean().item(),0)
        self.assertAlmostEqual((x**2).mean().item(),1,places=4)
