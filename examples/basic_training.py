from originml import Scalar

w, b = Scalar(0), Scalar(0)
for epoch in range(1000):
    loss = sum((w*x+b-2*x)**2 for x in range(1, 6))/5
    loss.backward()
    for p in (w, b):
        p.data -= 0.01*p.grad
print(f'Weight: {w.data:.4f}, bias: {b.data:.4f}')
print(f'Prediction for 10: {(w*10+b).data:.4f}')
