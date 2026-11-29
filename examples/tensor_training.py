from originml import Tensor
from originml.optim import SGD

def main():
    x = Tensor([[1],[2],[3],[4],[5]])
    y = Tensor([[2],[4],[6],[8],[10]])
    w = Tensor([[0]])
    b = Tensor([0])
    optimizer = SGD(w.parameters()+b.parameters(), lr=0.01)
    for _ in range(1000):
        optimizer.zero_grad()
        loss = ((x@w+b-y)**2).mean()
        loss.backward()
        optimizer.step()
    print("Weight:", w.data)
    print("Bias:", b.data)
    print("Prediction:", (Tensor([[10]])@w+b).item())

if __name__ == "__main__":
    main()
