import random

class Dataset:
    def __init__(self, inputs, targets):
        self.inputs, self.targets = list(inputs), list(targets)
        if len(self.inputs) != len(self.targets) or not self.inputs:
            raise ValueError("Expected equal nonempty inputs and targets")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]

class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, seed=None):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            self.rng.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            yield [self.dataset[i] for i in indices[start:start+self.batch_size]]
