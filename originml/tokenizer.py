"""Dependency-free tokenizers. Special IDs are never inferred from raw text."""
import json
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")

class ByteTokenizer:
    vocab_size = 260

    def encode(self, text, bos=False, eos=False):
        return ([BOS] if bos else []) + [b+4 for b in text.encode("utf-8")] + ([EOS] if eos else [])

    def decode(self, ids, skip_special=True):
        chunks, buffer = [], bytearray()
        for i in ids:
            if type(i) is not int or not 0 <= i < self.vocab_size:
                raise ValueError("Invalid token ID")
            if i < 4:
                if not skip_special:
                    chunks.append(buffer.decode("utf-8", errors="replace"))
                    buffer.clear()
                    chunks.append(SPECIAL[i])
            else:
                buffer.extend(self._bytes(i))
        chunks.append(buffer.decode("utf-8", errors="replace"))
        return "".join(chunks)

    def _bytes(self, i):
        return bytes([i-4])

class CharacterTokenizer:
    def __init__(self, characters=()):
        self.characters = sorted(set(characters))
        if any(not isinstance(c,str) or len(c)!=1 for c in self.characters):
            raise ValueError("Expected individual characters")
        self.lookup = {c:i+4 for i,c in enumerate(self.characters)}

    @classmethod
    def train(cls, texts):
        return cls(c for text in texts for c in text)

    @property
    def vocab_size(self):
        return len(self.characters)+4

    def encode(self, text, bos=False, eos=False):
        return ([BOS] if bos else [])+[self.lookup.get(c,UNK) for c in text]+([EOS] if eos else [])

    def decode(self, ids, skip_special=True):
        result = []
        for i in ids:
            if type(i) is not int or not 0 <= i < self.vocab_size:
                raise ValueError("Invalid token ID")
            if i >= 4:
                result.append(self.characters[i-4])
            elif i == UNK:
                result.append("�" if skip_special else SPECIAL[i])
            elif not skip_special:
                result.append(SPECIAL[i])
        return "".join(result)

    def save(self, path):
        Path(path).write_text(json.dumps({"format":1,"type":"character","characters":self.characters}),encoding="utf-8")

    @classmethod
    def load(cls,path):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if obj.get("format") != 1 or obj.get("type") != "character":
            raise ValueError("Invalid character vocabulary")
        return cls(obj["characters"])

def _merge(ids, pair, new_id):
    result, i = [], 0
    while i < len(ids):
        if i+1 < len(ids) and (ids[i],ids[i+1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result

class BPETokenizer(ByteTokenizer):
    def __init__(self, merges=()):
        self.merges = []
        self.tokens = {i+4:bytes([i]) for i in range(256)}
        seen = set()
        for pair in merges:
            pair = tuple(pair)
            if len(pair)!=2 or any(type(i) is not int or i not in self.tokens for i in pair) or pair in seen:
                raise ValueError("Invalid merge")
            new_id = 260+len(self.merges)
            self.tokens[new_id] = self.tokens[pair[0]]+self.tokens[pair[1]]
            self.merges.append(pair)
            seen.add(pair)

    @property
    def vocab_size(self):
        return 260+len(self.merges)

    @classmethod
    def train(cls, texts, vocab_size=300, min_frequency=2):
        if type(vocab_size) is not int or vocab_size < 260 or type(min_frequency) is not int or min_frequency < 1:
            raise ValueError("Invalid BPE training settings")
        corpus = [ByteTokenizer().encode(text) for text in texts]
        merges = []
        while 260+len(merges) < vocab_size:
            counts = Counter(pair for ids in corpus for pair in zip(ids,ids[1:]))
            if not counts:
                break
            pair = min(counts, key=lambda p:(-counts[p],p))
            if counts[pair] < min_frequency:
                break
            new_id = 260+len(merges)
            corpus = [_merge(ids,pair,new_id) for ids in corpus]
            merges.append(pair)
        return cls(merges)

    def encode(self,text,bos=False,eos=False):
        ids = super().encode(text)
        for i,pair in enumerate(self.merges):
            ids = _merge(ids,pair,260+i)
        return ([BOS] if bos else [])+ids+([EOS] if eos else [])

    def _bytes(self,i):
        return self.tokens[i]

    def save(self,path):
        Path(path).write_text(json.dumps({"format":1,"type":"bpe","merges":self.merges}),encoding="utf-8")

    @classmethod
    def load(cls,path):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if obj.get("format") != 1 or obj.get("type") != "bpe":
            raise ValueError("Invalid BPE vocabulary")
        return cls(obj["merges"])
