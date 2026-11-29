from originml.nn import MLP
from originml.optim import Adam
from originml.data import Dataset, DataLoader
from originml.trainer import Trainer
from originml.checkpoint import save_checkpoint, load_checkpoint

def main():
    x = [[0,0],[0,1],[1,0],[1,1]]
    data = Dataset(x, [0,1,1,0])
    model = MLP(2, [4,1], seed=42)
    history = Trainer(model, Adam(model.parameters(), lr=0.03)).fit(
        DataLoader(data, batch_size=4), epochs=500)
    save_checkpoint(model, "xor.checkpoint.json")
    restored = load_checkpoint(MLP(2,[4,1]), "xor.checkpoint.json")
    print("Final training loss:", history[-1])
    for v in x:
        print(v, restored(v)[0].data)

if __name__ == "__main__":
    main()
