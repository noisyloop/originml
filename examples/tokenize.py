from originml.tokenizer import BPETokenizer, ByteTokenizer, CharacterTokenizer
from originml.language_data import LanguageDataset

def main():
    corpus = ["hello world", "hello there", "hello world", "OriginML learns language"]
    text = "hello world"
    for tokenizer in (CharacterTokenizer.train(corpus), ByteTokenizer(), BPETokenizer.train(corpus,280)):
        ids = tokenizer.encode(text)
        print(type(tokenizer).__name__, tokenizer.vocab_size, ids, tokenizer.decode(ids))
    tokenizer = BPETokenizer.train(corpus,280)
    tokenizer.save("tokenizer.json")
    dataset = LanguageDataset(corpus,tokenizer,context_length=2)
    print("Next-token example:",dataset[0])

if __name__ == "__main__":
    main()
