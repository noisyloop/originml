import tempfile
import unittest
from pathlib import Path
from originml import Scalar
from originml.nn import MLP
from originml.optim import Adam
from originml.data import Dataset, DataLoader
from originml.trainer import Trainer
from originml.checkpoint import save_checkpoint, load_checkpoint

class TrainingTests(unittest.TestCase):
    def test_batches(self):
        data = Dataset([[0],[1],[2]], [0,1,2])
        self.assertEqual([len(b) for b in DataLoader(data, 2)], [2,1])

    def test_adam(self):
        p = Scalar(2)
        opt = Adam([p], lr=0.1)
        (p**2).backward()
        opt.step()
        self.assertAlmostEqual(p.data, 1.9)

    def test_training_and_checkpoint(self):
        x = [[0,0],[0,1],[1,0],[1,1]]
        model = MLP(2,[4,1],seed=42)
        history = Trainer(model, Adam(model.parameters(), lr=0.03)).fit(
            DataLoader(Dataset(x,[0,1,1,0]),4),500)
        self.assertLess(history[-1], 0.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"model.json"
            save_checkpoint(model,path)
            restored = load_checkpoint(MLP(2,[4,1]),path)
            self.assertEqual([model(v)[0].data for v in x],
                             [restored(v)[0].data for v in x])
            with self.assertRaises(ValueError):
                load_checkpoint(MLP(2,[3,1]),path)
