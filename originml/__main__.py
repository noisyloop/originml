import argparse
from pathlib import Path
from .tokenizer import CharacterTokenizer, BPETokenizer, ByteTokenizer
from .transformer import TransformerConfig, TransformerLM
from .language_data import LanguageDataset
from .data import DataLoader
from .language_model import train_language
from .optim import Adam
import json

def main():
    parser = argparse.ArgumentParser(prog="originml")
    sub = parser.add_subparsers(dest="command",required=True)
    train = sub.add_parser("train")
    train.add_argument("files",nargs="+")
    train.add_argument("--output",default="checkpoints/model")
    train.add_argument("--context",type=int,default=4)
    train.add_argument("--dimensions",type=int,default=8)
    train.add_argument("--heads",type=int,default=2)
    train.add_argument("--layers",type=int,default=1)
    train.add_argument("--epochs",type=int,default=3)
    train.add_argument("--batch-size",type=int,default=2)
    train.add_argument("--lr",type=float,default=0.01)
    train.add_argument("--seed",type=int,default=42)
    train.add_argument("--tokenizer",choices=["character","bpe","byte"],default="character")
    train.add_argument("--vocab-size",type=int,default=280)
    infer = sub.add_parser("generate")
    infer.add_argument("model")
    infer.add_argument("prompt")
    infer.add_argument("--max-new-tokens",type=int,default=30)
    infer.add_argument("--temperature",type=float,default=0.8)
    infer.add_argument("--top-k",type=int)
    infer.add_argument("--top-p",type=float,default=1.0)
    infer.add_argument("--repetition-penalty",type=float,default=1.0)
    infer.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()
    if args.command == "train":
        texts = [Path(p).read_text(encoding="utf-8") for p in args.files]
        if args.tokenizer == "character":
            tokenizer = CharacterTokenizer.train(texts)
        elif args.tokenizer == "bpe":
            tokenizer = BPETokenizer.train(texts,args.vocab_size)
        else:
            tokenizer = ByteTokenizer()
        model = TransformerLM(TransformerConfig(tokenizer.vocab_size,args.context,args.dimensions,args.heads,args.layers,2),seed=args.seed)
        loader = DataLoader(LanguageDataset(texts,tokenizer,args.context),args.batch_size,True,args.seed)
        optimizer = Adam(model.parameters(),lr=args.lr)
        if args.epochs < 1:
            parser.error("epochs must be positive")
        print("Parameters:",model.parameter_count(),flush=True)
        for epoch in range(args.epochs):
            loss = train_language(model,loader,optimizer,1)[0]
            print(f"Epoch {epoch+1}/{args.epochs}: loss={loss:.6f}",flush=True)
        folder = Path(args.output)
        folder.mkdir(parents=True,exist_ok=True)
        model.save(folder/"model.checkpoint.json")
        if args.tokenizer == "byte":
            (folder/"tokenizer.json").write_text(json.dumps({"format":1,"type":"byte"}),encoding="utf-8")
        else:
            tokenizer.save(folder/"tokenizer.json")
        print("Saved to",folder)
    else:
        folder = Path(args.model)
        model = TransformerLM.load(folder/"model.checkpoint.json")
        path = folder/"tokenizer.json"
        kind = json.loads(path.read_text(encoding="utf-8"))["type"]
        if kind == "byte":
            tokenizer = ByteTokenizer()
        elif kind == "character":
            tokenizer = CharacterTokenizer.load(path)
        elif kind == "bpe":
            tokenizer = BPETokenizer.load(path)
        else:
            raise ValueError("Unknown tokenizer")
        if tokenizer.vocab_size != model.vocab_size:
            raise ValueError("Tokenizer vocabulary size mismatch")
        ids = model.generate(tokenizer.encode(args.prompt,bos=True),args.max_new_tokens,args.temperature,args.top_k,args.top_p,args.repetition_penalty,args.seed)
        print(tokenizer.decode(ids))

if __name__ == "__main__":
    main()
