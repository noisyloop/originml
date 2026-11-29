# OriginML

**Intelligence from first principles.**

A lightweight, modular machine learning framework and local AI engine built from scratch in Python. OriginML is an educational project exploring the foundations of neural networks and eventually local language models, without relying on PyTorch or TensorFlow.

## Current features

- Scalar and multidimensional tensor reverse-mode automatic differentiation
- Broadcasting, reshape, transpose, axis reductions and broadcasted batched matrix multiplication
- Stable softmax, log-softmax, cross-entropy, tensor Linear and LayerNorm
- Neurons, dense layers and multilayer perceptrons
- Tanh and ReLU activations
- Mean squared error, SGD and Adam
- Datasets, shuffled mini-batches and reusable training loops
- JSON model parameter checkpoints
- Linear regression and XOR examples

- Character, UTF-8 byte and trainable byte-pair tokenizers
- Next-token language datasets
- Trainable token and positional embeddings
- Scaled dot-product attention and causal multi-head self-attention
- Configurable GPT-style decoder-only transformer with GELU and residual connections
- Bigram language model, text sampling and JSON model persistence

- Local SQLite memory, conversation history and token-budgeted retrieval

## Getting started

Requires Python 3.10 or newer. No third-party runtime dependencies.

```sh
git clone https://github.com/noisyloop/originml.git
cd originml
python -m examples.basic_training
python -m examples.xor
python -m examples.train_checkpoint
python -m examples.tensor_training
python -m examples.tokenize
python -m examples.bigram
python -m examples.attention_demo
python -m examples.transformer_demo
python -m examples.memory_demo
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

## Tensor engine

```python
from originml import Tensor

a = Tensor([[1,2],[3,4]])
b = Tensor([[5],[6]])
c = a @ b
c.sum().backward()
print(c.data)  # [[17.0], [39.0]]
print(b.grad)  # [[4.0], [6.0]]
```

Tensors support arbitrary positive-dimensional shapes, integer indexing, broadcasting, elementwise arithmetic, reshape, transpose, ReLU, Tanh, sum and mean. Matrix multiplication supports rank-2 and higher inputs with broadcastable batch dimensions. Tensor parameters can be passed to SGD or Adam via `parameters()`. Reshape and indexing share scalar nodes. For non-scalar backward passes, supply an explicit gradient of matching shape.

## Advanced tensor layers

```python
from originml import Tensor
from originml.tensor_nn import Linear, LayerNorm
from originml.loss import cross_entropy

layer = Linear(3, 2)
logits = layer(Tensor([[1, 2, 3]]))
loss = cross_entropy(logits, [1])
loss.backward()
print(logits.softmax().data)
```

Reductions accept an integer axis (including negative axes) and optional keepdims. Cross-entropy expects integer class IDs in a flat sequence matching the leading dimensions of the logits. Linear and LayerNorm expose scalar parameters compatible with SGD and Adam.

## Tokenization

```python
from originml.tokenizer import BPETokenizer
from originml.language_data import LanguageDataset

corpus = ["hello world", "hello there", "hello world"]
tokenizer = BPETokenizer.train(corpus, vocab_size=280)
ids = tokenizer.encode("hello world", bos=True, eos=True)
print(ids)
print(tokenizer.decode(ids))
tokenizer.save("tokenizer.json")
tokenizer = BPETokenizer.load("tokenizer.json")
dataset = LanguageDataset(corpus, tokenizer, context_length=2)
print(dataset[0])
```

ByteTokenizer supports all UTF-8 text without training. CharacterTokenizer learns characters and uses UNK for unseen characters. BPE learns deterministic byte merges over whole documents, without pre-tokenization. Its actual vocabulary can be smaller than the requested maximum. Special IDs are PAD=0, BOS=1, EOS=2, UNK=3. LanguageDataset creates full shifted windows within each document; short documents may be skipped. It is compatible with DataLoader.

## First language model

```python
from originml.tokenizer import CharacterTokenizer
from originml.language_data import LanguageDataset
from originml.data import DataLoader
from originml.language_model import BigramLM, train_language
from originml.optim import Adam

corpus = ["hello world", "hello there", "hello world"]
tokenizer = CharacterTokenizer.train(corpus)
model = BigramLM(tokenizer.vocab_size, dimensions=8, seed=42)
loader = DataLoader(LanguageDataset(corpus, tokenizer, 4), batch_size=8)
history = train_language(model, loader, Adam(model.parameters(), lr=0.03), epochs=30)
ids = model.generate(tokenizer.encode("h", bos=True), max_new_tokens=30, top_k=3, seed=42)
print(tokenizer.decode(ids))
model.save("bigram.checkpoint.json")
tokenizer.save("tokenizer.json")
model = BigramLM.load("bigram.checkpoint.json")
```

Embedding gathers shared trainable scalar nodes, so repeated token IDs accumulate gradients. PositionalEmbedding provides learned position vectors for future attention layers. BigramLM uses only the latest token for each prediction; it does not yet use positional embeddings or attention. Generation supports greedy decoding (temperature=0), temperature sampling, top-k and EOS stopping. Always use the same tokenizer vocabulary when restoring a model. Model files do not contain optimizer state.

## Attention

```python
from originml import Tensor
from originml.attention import MultiHeadAttention

attention = MultiHeadAttention(dimensions=4, heads=2)
x = Tensor([[1,2,3,4], [4,3,2,1]])
output, weights = attention(x, return_weights=True)
print(output.shape)  # (2, 4)
print(weights.shape) # (2, 2, 2)
output.sum().backward()
```

Attention supports unbatched (time, features) and batched (batch, time, features) inputs. Causal masking is enabled by default and assigns exactly zero probability to future positions. Returned weights have shape (heads, time, time) or (batch, heads, time, time). The lower-level scaled_dot_product_attention function also supports noncausal attention with compatible query, key and value tensors. Padding masks and KV caching are not implemented yet.

## Transformer

```python
from originml.transformer import TransformerConfig, TransformerLM
from originml.loss import cross_entropy
from originml.optim import Adam

config = TransformerConfig(vocab_size=8, context_length=4,
                           dimensions=8, heads=2, layers=1)
model = TransformerLM(config, seed=42)
optimizer = Adam(model.parameters(), lr=0.01)
optimizer.zero_grad()
loss = cross_entropy(model([[1,4,5]]), [4,5,2])
loss.backward()
optimizer.step()
print(model.parameter_count())
```

The decoder uses learned token and position embeddings, pre-normalized causal attention, residual connections, a GELU feed-forward network and final normalization. Inputs are a sequence or rectangular batch of integer token IDs. Outputs are vocabulary logits at every position. Optional return_weights exposes attention matrices for each block. The existing train_language function supports this model. Transformer generation and JSON persistence are supported. Start with very small configurations because the scalar-backed engine is computationally expensive.

## Local training and generation

Create a small UTF-8 text file called corpus.txt, then run:

```sh
python -m originml train corpus.txt --epochs 3 --output checkpoints/model
python -m originml generate checkpoints/model "hello" --max-new-tokens 20 --top-k 5
```

Training supports character (default), byte and BPE tokenizers. Use `python -m originml train --help` and `python -m originml generate --help` for settings. The output directory contains model.checkpoint.json and tokenizer.json; keep them together. Generation uses a rolling context window, greedy decoding at temperature zero, optional top-k/top-p sampling and repetition penalties. It recomputes attention for each new token. Training loss is reported each epoch. Checkpoints do not preserve optimizer state. Use tiny corpora and models initially; this is educational software, not a pretrained chatbot.

## Persistent memory

```python
from originml.memory import MemoryStore
from originml.conversation import Conversation

with MemoryStore("memory.sqlite3") as store:
    store.set_setting("identity", "Origin, a local AI")
    memory_id = store.remember("The project uses Python.")
    print(store.search("Python"))
    store.edit(memory_id, "The project uses pure Python.")
    store.forget(memory_id)
    # With an already trained model and matching tokenizer:
    # chat = Conversation(model, tokenizer, store, session="default")
    # print(chat.reply("What language does the project use?"))
```

Memories are explicitly saved, searched by overlapping case-folded words and ranked by overlap then recency. Conversation history is isolated by session; memories and settings are shared within a database. Context construction prioritizes the latest prompt and recent history, adding identity and matching memories only when they fit. Tiny context windows may omit all memories or truncate the prompt. Conversation formatting requires a suitably trained model; retrieval does not guarantee accurate answers. The SQLite database is local but not encrypted. Deleting records is not secure erasure. No automatic fact extraction is performed.

## Project structure

```text
originml/
  core/        Scalar and tensor arithmetic and autograd
  nn.py        Neural networks
  tensor_nn.py Tensor layers and initialization
  loss.py      Loss functions
  optim.py     Optimizers
  data.py      Datasets and batching
  tokenizer.py Character, byte and BPE tokenizers
  language_data.py Next-token training windows
  language_model.py Bigram model and language training
  attention.py Scaled dot-product and multi-head attention
  transformer.py GPT-style decoder architecture
  generation.py Autoregressive sampling
  memory.py    SQLite memory and history
  conversation.py Context construction and conversation API
  __main__.py Local training and inference CLI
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
- [x] Multidimensional tensors and matrix operations
- [x] Advanced tensor operations and layers
- [x] Tokenization and language datasets
- [x] Embeddings and baseline bigram language model
- [x] Attention mechanism
- [x] Transformer architecture
- [x] Generative language model and local CLI
- [x] Persistent memory and conversation context
- [x] Local interface

## Limitations

Early experimental software, currently CPU-only, with tensors backed by individual Scalar objects rather than optimized array kernels. Not a production ML framework or a conversational AI yet. Backward passes reset gradients in the current graph. Checkpoints do not support exact training resumption and support the scalar MLP API and separate BigramLM and TransformerLM save/load APIs. Tensor slicing, empty dimensions, multi-axis reductions and rank-1 matrix multiplication are not implemented yet.

## License

No license has been selected yet. Public visibility does not grant permission to redistribute or modify this project.

## Desktop application (Phase 12)

Run `python -m originml.desktop` from the repository. Tkinter must be available in your Python installation (on some Linux distributions install the system python3-tk package). Train using local UTF-8 text files or load an existing model directory containing model.checkpoint.json and tokenizer.json. The desktop provides chat, session switching, history clearing, memory editing, identity and temperature/token controls. Training uses the CLI defaults except for epoch count; training output appears when the job finishes. Load the trained directory after training. Memory is stored in ~/.originml/memory.sqlite3. Operations run in a background thread, with a separate SQLite connection for inference. No network services are required. The GUI and full end-to-end workflow still require runtime verification. All twelve foundational phases have been implemented; this is an educational prototype, not a production chatbot.

## OriginML Studio (Phase 13)

For a basic browser chat interface, first train a model using the CLI, then run:

```sh
python -m originml.studio checkpoints/model
```

Open http://127.0.0.1:8765 in your browser. Use the sidebar to start or switch conversations and adjust temperature and response length. Studio shares the desktop application's local SQLite history. Select a model directory at launch; restart the server to change models. Stop with Ctrl+C. The server binds to loopback only and is intended for single-user local use, not network deployment. Responses are returned after generation completes. No external packages or web assets are required. Runtime browser verification is pending.

### Custom instructions

Enter instructions in the Studio sidebar and click Save instructions. Clear the field and save to disable them. Instructions are global across sessions, stored locally in SQLite, and used by the shared conversation engine (including desktop chat). The current prompt has first priority; instructions take priority over history, identity and retrieved memories when the complete instructions fit. Small context windows may omit instructions, and an untrained or non-instruction-tuned model may not follow them reliably. The field accepts up to 4000 characters, not a guarantee that they fit the model's token budget.
