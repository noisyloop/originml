import random
from originml.tensor_nn import Embedding, PositionalEmbedding
from originml.attention import MultiHeadAttention
from originml.tokenizer import CharacterTokenizer

def main():
    text = "hello"
    tokenizer = CharacterTokenizer.train([text])
    ids = tokenizer.encode(text)
    rng = random.Random(42)
    tokens = Embedding(tokenizer.vocab_size,8,rng)
    positions = PositionalEmbedding(16,8,rng)
    attention = MultiHeadAttention(8,2,rng=rng)
    output,weights = attention(tokens(ids)+positions(len(ids)),return_weights=True)
    print("Output shape:",output.shape)
    for h,matrix in enumerate(weights.data):
        print("Head",h+1)
        print("       "+" ".join(f"{c:>6}" for c in text))
        for c,row in zip(text,matrix):
            print(f"{c:>6} "+" ".join(f"{v:6.3f}" for v in row))

if __name__ == "__main__":
    main()
