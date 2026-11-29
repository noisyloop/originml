"""Small GPT-style decoder built entirely on OriginML."""
from dataclasses import dataclass
import random
from .tensor_nn import Embedding, PositionalEmbedding, Linear, LayerNorm
from .attention import MultiHeadAttention

@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    context_length: int = 16
    dimensions: int = 16
    heads: int = 2
    layers: int = 2
    ff_multiplier: int = 4

    def __post_init__(self):
        values = (self.vocab_size,self.context_length,self.dimensions,self.heads,self.layers,self.ff_multiplier)
        if any(type(v) is not int or v < 1 for v in values) or self.vocab_size < 4:
            raise ValueError("Invalid transformer configuration")
        if self.dimensions % self.heads:
            raise ValueError("Dimensions must be divisible by heads")

class FeedForward:
    def __init__(self, config, rng=None):
        hidden = config.dimensions*config.ff_multiplier
        self.up = Linear(config.dimensions,hidden,rng)
        self.down = Linear(hidden,config.dimensions,rng)

    def __call__(self,x):
        return self.down(self.up(x).gelu())

    def parameters(self):
        return self.up.parameters()+self.down.parameters()

class TransformerBlock:
    def __init__(self,config,rng=None):
        self.norm1 = LayerNorm(config.dimensions)
        self.attention = MultiHeadAttention(config.dimensions,config.heads,causal=True,rng=rng)
        self.norm2 = LayerNorm(config.dimensions)
        self.feed_forward = FeedForward(config,rng)

    def __call__(self,x,return_weights=False):
        a,w = self.attention(self.norm1(x),return_weights=True)
        x = x+a
        x = x+self.feed_forward(self.norm2(x))
        return (x,w) if return_weights else x

    def parameters(self):
        return [p for module in (self.norm1,self.attention,self.norm2,self.feed_forward) for p in module.parameters()]

class TransformerLM:
    def __init__(self,config,seed=None):
        self.config = config
        self.vocab_size = config.vocab_size
        rng = random.Random(seed)
        self.tokens = Embedding(config.vocab_size,config.dimensions,rng)
        self.positions = PositionalEmbedding(config.context_length,config.dimensions,rng)
        self.blocks = [TransformerBlock(config,rng) for _ in range(config.layers)]
        self.norm = LayerNorm(config.dimensions)
        self.head = Linear(config.dimensions,config.vocab_size,rng)

    def __call__(self,ids,return_weights=False):
        x = self.tokens(ids)
        if x.ndim not in (2,3):
            raise ValueError("Expected token sequence or batch of sequences")
        length = x.shape[-2]
        if length > self.config.context_length:
            raise ValueError("Sequence exceeds context length")
        x = x+self.positions(length)
        weights = []
        for block in self.blocks:
            if return_weights:
                x,w = block(x,return_weights=True)
                weights.append(w)
            else:
                x = block(x)
        logits = self.head(self.norm(x))
        return (logits,weights) if return_weights else logits

    def parameters(self):
        return [p for module in (self.tokens,self.positions,*self.blocks,self.norm,self.head) for p in module.parameters()]

    def parameter_count(self):
        return len(self.parameters())

    def generate(self, ids, max_new_tokens=50, temperature=1.0, top_k=None,
                 top_p=1.0, repetition_penalty=1.0, seed=None):
        from .generation import generate
        return generate(self, ids, max_new_tokens, temperature, top_k,
                        top_p, repetition_penalty, seed)

    def save(self, path):
        import json
        from dataclasses import asdict
        from pathlib import Path
        Path(path).write_text(json.dumps({"format":1,"type":"transformer",
            "config":asdict(self.config),"parameters":[p.data for p in self.parameters()]},
            allow_nan=False),encoding="utf-8")

    @classmethod
    def load(cls,path):
        import json
        import math
        from pathlib import Path
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != 1 or payload.get("type") != "transformer":
            raise ValueError("Invalid transformer checkpoint")
        model = cls(TransformerConfig(**payload["config"]))
        params, values = model.parameters(), payload["parameters"]
        if len(params)!=len(values) or not all(type(v) in (int,float) and math.isfinite(v) for v in values):
            raise ValueError("Invalid checkpoint parameters")
        for p,v in zip(params,values):
            p.data = float(v)
        return model
