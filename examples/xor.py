from originml.nn import MLP
from originml.loss import mse
from originml.optim import SGD

def train(epochs=1000):
    model = MLP(2, [4, 1], seed=42)
    optimizer = SGD(model.parameters(), lr=0.1)
    x = [[0,0], [0,1], [1,0], [1,1]]
    y = [0,1,1,0]
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = mse([model(v)[0] for v in x], y)
        loss.backward()
        optimizer.step()
    return model

if __name__ == "__main__":
    model = train()
    for x in [[0,0], [0,1], [1,0], [1,1]]:
        print(f"{x}: {model(x)[0].data:.4f}")
