import json
import math
import random
from pathlib import Path
from .tensor_nn import Embedding, Linear
from .loss import cross_entropy
from .tokenizer import BOS, EOS, PAD

class BigramLM:
    def __init__(self, vocab_size, dimensions=16, seed=None):
        if vocab_size < 4:
            raise ValueError("Vocabulary must include special tokens")
        self.vocab_size, self.dimensions = vocab_size, dimensions
        rng = random.Random(seed)
        self.embedding = Embedding(vocab_size, dimensions, rng)
        self.head = Linear(dimensions, vocab_size, rng)

    def __call__(self, ids):
        return self.head(self.embedding(ids))

    def parameters(self):
        return self.embedding.parameters()+self.head.parameters()

    def generate(self, ids, max_new_tokens=50, temperature=1.0, top_k=None, seed=None):
        if not math.isfinite(temperature) or temperature < 0 or type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Invalid generation settings")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("Invalid top_k")
        result = list(ids) or [BOS]
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in result):
            raise ValueError("Invalid prompt ID")
        rng = random.Random(seed)
        for _ in range(max_new_tokens):
            scores = self([result[-1]]).data[0]
            candidates = sorted((i for i in range(self.vocab_size) if i not in (PAD,BOS)), key=lambda i:scores[i], reverse=True)
            if top_k is not None:
                candidates = candidates[:top_k]
            if temperature == 0:
                token = candidates[0]
            else:
                peak = scores[candidates[0]]
                weights = [math.exp((scores[i]-peak)/temperature) for i in candidates]
                token = rng.choices(candidates, weights=weights, k=1)[0]
            result.append(token)
            if token == EOS:
                break
        return result

    def save(self, path):
        payload = {"format":1,"type":"bigram","vocab_size":self.vocab_size,
                   "dimensions":self.dimensions,"parameters":[p.data for p in self.parameters()]}
        Path(path).write_text(json.dumps(payload,allow_nan=False),encoding="utf-8")

    @classmethod
    def load(cls,path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != 1 or payload.get("type") != "bigram":
            raise ValueError("Invalid model format")
        model = cls(payload["vocab_size"],payload["dimensions"])
        params, values = model.parameters(),payload["parameters"]
        if len(params)!=len(values) or not all(type(v) in (int,float) and math.isfinite(v) for v in values):
            raise ValueError("Invalid model parameters")
        for p,v in zip(params,values):
            p.data = float(v)
        return model

def train_language(model, loader, optimizer, epochs=1):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Invalid epoch count")
    history = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for batch in loader:
            inputs, targets = zip(*batch)
            labels = [t for row in targets for t in row]
            optimizer.zero_grad()
            loss = cross_entropy(model(inputs),labels)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(labels)
            count += len(labels)
        if not count:
            raise ValueError("Empty loader")
        history.append(total/count)
    return history
