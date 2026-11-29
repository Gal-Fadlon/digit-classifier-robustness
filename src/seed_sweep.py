"""Select a checkpoint on validation error separately for each initialization."""
import argparse
from copy import deepcopy
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from model import NeuralNet


@torch.no_grad()
def error(model, loader):
    model.eval()
    mistakes = sum((model(x.flatten(1)).argmax(1) != y).sum().item() for x, y in loader)
    return mistakes / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(4)
    options = dict(root='data', transform=transforms.ToTensor(), download=True)
    train, val = random_split(datasets.MNIST(train=True, **options), [50000, 10000],
                              generator=torch.Generator().manual_seed(42))
    validation = DataLoader(val, batch_size=512)
    test = DataLoader(datasets.MNIST(train=False, **options), batch_size=512)
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = NeuralNet(784, 500, 10)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        best = float('inf')
        for epoch in range(args.epochs):
            model.train()
            for x, y in DataLoader(train, batch_size=100, shuffle=True):
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(model(x.flatten(1)), y).backward()
                optimizer.step()
            score = error(model, validation)
            if score < best:
                best, state, selected = score, deepcopy(model.state_dict()), epoch + 1
        model.load_state_dict(state)
        print(f'Seed {seed}, epoch {selected}, validation error {best:.2%}, test error {error(model,test):.2%}')


if __name__ == '__main__':
    main()
