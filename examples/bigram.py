from originml.tokenizer import CharacterTokenizer
from originml.language_data import LanguageDataset
from originml.data import DataLoader
from originml.language_model import BigramLM, train_language
from originml.optim import Adam

def main():
    corpus = ["hello world", "hello there", "hello world"]
    tokenizer = CharacterTokenizer.train(corpus)
    model = BigramLM(tokenizer.vocab_size, dimensions=8, seed=42)
    loader = DataLoader(LanguageDataset(corpus,tokenizer,4),batch_size=8,shuffle=True,seed=42)
    history = train_language(model,loader,Adam(model.parameters(),lr=0.03),epochs=30)
    print("Initial loss:",history[0],"Final loss:",history[-1])
    ids = model.generate(tokenizer.encode("h",bos=True),max_new_tokens=30,top_k=3,seed=42)
    print(tokenizer.decode(ids))
    model.save("bigram.checkpoint.json")
    tokenizer.save("tokenizer.json")

if __name__ == "__main__":
    main()
