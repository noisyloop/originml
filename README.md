# OriginML

**Intelligence from first principles.**

A lightweight, modular machine learning framework and local AI engine built from scratch in Python. OriginML is an educational project exploring the foundations of neural networks and eventually local language models, without relying on PyTorch or TensorFlow.

## Current features

- Scalar reverse-mode automatic differentiation
- Neurons, dense layers and multilayer perceptrons
- Tanh and ReLU activations
- Mean squared error, SGD and Adam
- Datasets, shuffled mini-batches and reusable training loops
- JSON model parameter checkpoints
- Linear regression and XOR examples

## Getting started

Requires Python 3.10 or newer. No third-party runtime dependencies.

```sh
git clone https://github.com/noisyloop/originml.git
cd originml
python -m examples.basic_training
python -m examples.xor
python -m examples.train_checkpoint
```

Optional editable installation (requires setuptools):

```sh
python -m pip install -e .
```

## Automatic differentiation

```python
from originml import Scalar

x = Scalar(3)
y = x*x + 2*x
y.backward()
print(y.data)  # 15.0
print(x.grad)  # 8.0
```

## Train and save a neural network

```python
from originml.nn import MLP
from originml.data import Dataset, DataLoader
from originml.optim import Adam
from originml.trainer import Trainer
from originml.checkpoint import save_checkpoint, load_checkpoint

data = Dataset([[0,0], [0,1], [1,0], [1,1]], [0,1,1,0])
model = MLP(2, [4,1], seed=42)
optimizer = Adam(model.parameters(), lr=0.03)
history = Trainer(model, optimizer).fit(
    DataLoader(data, batch_size=4), epochs=500
)
save_checkpoint(model, "xor.checkpoint.json")
restored = load_checkpoint(MLP(2, [4,1]), "xor.checkpoint.json")
print(restored([1,0])[0].data)
```

Checkpoints restore model weights into a matching architecture, not optimizer state or random number generator state.

## Project structure

```text
originml/
  core/        Scalar arithmetic and autograd
  nn.py        Neural networks
  loss.py      Loss functions
  optim.py     Optimizers
  data.py      Datasets and batching
  trainer.py   Training loops
  checkpoint.py Model persistence
examples/      Runnable demonstrations
tests/         Unit and integration tests
```

## Tests

```sh
python -m unittest discover -s tests -v
```

## Roadmap

- [x] Scalar engine and automatic differentiation
- [x] Neural networks, activations and optimizers
- [x] Datasets, training and model persistence
- [ ] Multidimensional tensors and matrix operations
- [ ] Tokenization and embeddings
- [ ] Attention and transformer architecture
- [ ] Generative language model
- [ ] Local interface and memory

## Limitations

Early experimental software, currently CPU-only and scalar-based. Not a production ML framework or a conversational AI yet. Backward passes reset gradients in the current graph. Checkpoints do not support exact training resumption.

## License

No license has been selected yet. Public visibility does not grant permission to redistribute or modify this project.
