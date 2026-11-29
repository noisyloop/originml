from originml.transformer import TransformerConfig, TransformerLM
from originml.tokenizer import CharacterTokenizer
from originml.language_data import LanguageDataset
from originml.data import DataLoader
from originml.language_model import train_language
from originml.optim import Adam

def main():
    corpus = ["hello world","hello there","hello world"]
    tokenizer = CharacterTokenizer.train(corpus)
    config = TransformerConfig(tokenizer.vocab_size,context_length=4,dimensions=8,heads=2,layers=1,ff_multiplier=2)
    model = TransformerLM(config,seed=42)
    loader = DataLoader(LanguageDataset(corpus,tokenizer,4),batch_size=2,shuffle=True,seed=42)
    print("Parameters:",model.parameter_count())
    history = train_language(model,loader,Adam(model.parameters(),lr=0.01),epochs=3)
    print("Training losses:",history)
    logits, weights = model(tokenizer.encode("hell"),return_weights=True)
    print("Logits shape:",logits.shape)
    print("Attention shape:",weights[0].shape)
    print("Most probable next character:",tokenizer.decode([max(range(config.vocab_size),key=lambda i:logits.data[-1][i])]))

if __name__ == "__main__":
    main()
