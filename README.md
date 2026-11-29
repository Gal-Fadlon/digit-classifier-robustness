# Digit classifiers under label noise and random initialization

Two MNIST experiments isolate different sources of variation. The first changes the training labels seen by a nearest-neighbor classifier. The second changes the initial weights and minibatch order of a two-layer neural network while holding the validation split fixed.

## How far does a corrupted label travel?

Each of ten paired trials samples 200 training and 200 test examples from digits 2, 3, 5 and 6. The noisy condition replaces 30 training labels with a different class. Both conditions classify the same clean test images by Euclidean distance and majority vote.

| Neighbors | Clean training labels | 15% corrupted training labels |
| ---: | ---: | ---: |
| 1 | 8.55% error | 21.85% error |
| 5 | 7.90% error | 11.55% error |
| 7 | 8.20% error | 10.75% error |
| 11 | 9.15% error | 10.95% error |

Seven neighbors roughly halved the noisy-label error compared with one neighbor on these draws. The runner reports all six tested neighborhood sizes.

## Validation and seed sensitivity

A 784 → 500 → 10 ReLU network trains with Adam and cross entropy on all ten digit classes. The runner starts a fresh model and optimizer for each seed, saves the checkpoint with the lowest validation error, then evaluates it on the official test split. In a one-epoch check with seed zero, validation error was **5.29%** and test error was **4.77%**.

![Original experiment tracking test and validation error across epochs](assets/original-seed-sweep.png)

The figure is from the earlier exploratory sweep, whose training loop reused state across seeds. The independent-seed runner corrects this, so the figure illustrates historical trajectories.

## Run

```bash
python -m pip install -r requirements.txt
python src/neighbors.py
python src/seed_sweep.py --epochs 20 --seeds 0 1 2 3 4
```

Both commands download MNIST through torchvision on first use.
