import unittest
import tempfile
from pathlib import Path
from originml.transformer import TransformerConfig, TransformerLM
from originml.tokenizer import BOS, EOS

class GenerationTests(unittest.TestCase):
    def model(self):
        model = TransformerLM(TransformerConfig(6,2,4,2,1,2),seed=42)
        for p in model.parameters():
            p.data = 0
        return model

    def test_eos(self):
        model = self.model()
        model.head.bias.parameters()[EOS].data = 10
        self.assertEqual(model.generate([],5,temperature=0),[BOS,EOS])

    def test_context(self):
        model = self.model()
        model.head.bias.parameters()[4].data = 10
        self.assertEqual(model.generate([1,4,5],3,temperature=0),[1,4,5,4,4,4])

    def test_sampling(self):
        model = self.model()
        model.head.bias.parameters()[4].data = 10
        self.assertEqual(model.generate([BOS],3,top_k=1,top_p=0.5,seed=42),[BOS,4,4,4])
        self.assertEqual(model.generate([BOS],3,top_p=0.5,seed=42),[BOS,4,4,4])

    def test_checkpoint(self):
        model = TransformerLM(TransformerConfig(6,2,4,2,1,2),seed=42)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"model.json"
            model.save(path)
            restored = TransformerLM.load(path)
            self.assertEqual(model.config,restored.config)
            self.assertEqual(model([1,4]).data,restored([1,4]).data)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.model().generate([1],top_p=0)
        with self.assertRaises(ValueError):
            self.model().generate([99])
