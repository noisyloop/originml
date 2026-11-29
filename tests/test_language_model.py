import tempfile
import unittest
from pathlib import Path
from originml.tensor_nn import Embedding, PositionalEmbedding
from originml.language_model import BigramLM, train_language
from originml.tokenizer import CharacterTokenizer, BOS, EOS
from originml.language_data import LanguageDataset
from originml.data import DataLoader
from originml.optim import Adam

class LanguageModelTests(unittest.TestCase):
    def test_embedding_gradient(self):
        e = Embedding(4,3)
        x = e([[1,2],[1,1]])
        self.assertEqual(x.shape,(2,2,3))
        x.sum().backward()
        self.assertEqual(e.weight.grad,[[0]*3,[3]*3,[1]*3,[0]*3])

    def test_position(self):
        e = PositionalEmbedding(5,2)
        self.assertEqual(e(2,offset=1).data,e.weight.data[1:3])
        with self.assertRaises(ValueError):
            e(6)

    def test_training(self):
        t = CharacterTokenizer.train(["abab"])
        model = BigramLM(t.vocab_size,4,seed=42)
        loader = DataLoader(LanguageDataset(["abab"],t,1),batch_size=5)
        history = train_language(model,loader,Adam(model.parameters(),lr=0.05),epochs=40)
        self.assertLess(history[-1],history[0])
        self.assertEqual(model.generate(t.encode("a"),1,temperature=0)[-1],t.encode("b")[0])

    def test_generation(self):
        model = BigramLM(6,3,seed=1)
        for p in model.parameters():
            p.data = 0
        model.head.bias.parameters()[EOS].data = 10
        self.assertEqual(model.generate([],5,temperature=0),[BOS,EOS])
        self.assertEqual(model.generate([BOS],5,top_k=1,seed=1),[BOS,EOS])

    def test_save_load(self):
        model = BigramLM(6,3,seed=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"model.json"
            model.save(path)
            restored = BigramLM.load(path)
            self.assertEqual(model([[1,2]]).data,restored([[1,2]]).data)
