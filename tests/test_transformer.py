import unittest
from originml import Tensor
from originml.transformer import TransformerConfig, TransformerLM
from originml.loss import cross_entropy
from originml.optim import Adam

class TransformerTests(unittest.TestCase):
    def test_config(self):
        with self.assertRaises(ValueError):
            TransformerConfig(8,dimensions=5,heads=2)

    def test_shapes(self):
        model = TransformerLM(TransformerConfig(8,4,4,2,2,2),seed=42)
        logits, weights = model([[1,2,3],[3,2,1]],return_weights=True)
        self.assertEqual(logits.shape,(2,3,8))
        self.assertEqual(len(weights),2)
        self.assertEqual(weights[0].shape,(2,2,3,3))
        self.assertEqual(model([1,2]).shape,(2,8))
        self.assertEqual(model.parameter_count(),432)
        with self.assertRaises(ValueError):
            model([1,2,3,4,5])

    def test_causality(self):
        model = TransformerLM(TransformerConfig(8,4,4,2,2,2),seed=42)
        a = model([1,2,3]).data
        b = model([1,2,4]).data
        self.assertEqual(a[:2],b[:2])

    def test_gelu(self):
        x = Tensor([0.0])
        y = x.gelu()
        self.assertEqual(y.item(),0)
        y.backward()
        self.assertAlmostEqual(x.grad[0],0.5)

    def test_training(self):
        model = TransformerLM(TransformerConfig(6,3,4,2,1,2),seed=42)
        optimizer = Adam(model.parameters(),lr=0.01)
        inputs, targets = [[1,4,5]],[4,5,2]
        initial = cross_entropy(model(inputs),targets).item()
        for _ in range(20):
            optimizer.zero_grad()
            loss = cross_entropy(model(inputs),targets)
            loss.backward()
            optimizer.step()
        self.assertLess(cross_entropy(model(inputs),targets).item(),initial)
