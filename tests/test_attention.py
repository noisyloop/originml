import unittest
import random
from originml import Tensor
from originml.attention import scaled_dot_product_attention, MultiHeadAttention

class AttentionTests(unittest.TestCase):
    def test_uniform_attention(self):
        q = Tensor([[0,0],[0,0]])
        k = Tensor([[0,0],[0,0]])
        v = Tensor([[2,4],[6,8]])
        out,w = scaled_dot_product_attention(q,k,v,return_weights=True)
        self.assertEqual(w.data,[[0.5,0.5],[0.5,0.5]])
        self.assertEqual(out.data,[[4,6],[4,6]])

    def test_causal_mask(self):
        q = Tensor([[0],[0],[0]])
        v = Tensor([[2],[4],[6]])
        out,w = scaled_dot_product_attention(q,q,v,causal=True,return_weights=True)
        self.assertEqual(w.data[0],[1,0,0])
        self.assertEqual(w.data[1],[0.5,0.5,0])
        for row in w.data:
            self.assertAlmostEqual(sum(row),1)
        for row,expected in zip(out.data,[2,3,4]):
            self.assertAlmostEqual(row[0],expected)
        out[0].sum().backward()
        self.assertEqual(v.grad,[[1],[0],[0]])

    def test_heads_and_gradients(self):
        layer = MultiHeadAttention(4,2,rng=random.Random(42))
        x = Tensor([[[1,2,3,4],[4,3,2,1]]])
        out,w = layer(x,return_weights=True)
        self.assertEqual(out.shape,(1,2,4))
        self.assertEqual(w.shape,(1,2,2,2))
        self.assertEqual(len(layer.parameters()),80)
        (out**2).mean().backward()
        for projection in (layer.query,layer.key,layer.value,layer.output):
            self.assertTrue(any(abs(p.grad)>1e-12 for p in projection.parameters()))

    def test_no_future_leakage(self):
        layer = MultiHeadAttention(4,2,rng=random.Random(42))
        a = layer(Tensor([[1,2,3,4],[0,0,0,0]])).data
        b = layer(Tensor([[1,2,3,4],[9,8,7,6]])).data
        self.assertEqual(a[0],b[0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(5,2)
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(Tensor([[1]]),Tensor([[1],[2]]),Tensor([[1],[2]]),causal=True)
