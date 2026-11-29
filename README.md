# Which perturbations change a digit classifier's answer?

A mislabeled training image and a different random initialization perturb a classifier in different ways. Two MNIST experiments measure their effects separately. In the first, the images and distances stay fixed while training labels change. In the second, the labels and data split stay fixed while a neural network is freshly initialized and trained for each seed.

![Paired nearest-neighbor experiment and independent neural-network seed runs, showing where the perturbation enters each comparison](assets/architecture.svg)

## Corrupt the labels, keep the neighbors

Draw 200 training and 200 test examples from digits 2, 3, 5 and 6. Flatten their pixels, compute squared Euclidean distances, and rank the training examples for each test image. Replace 30 of the training labels with a different digit from the same four classes. Vote twice on the **same neighbor rankings**, once with clean labels and once with corrupted labels. Repeat the paired draw ten times. [Nearest-neighbor runner](src/neighbors.py)

| Neighbors voting | Clean test error | Test error after corrupting 15% of training labels |
| ---: | ---: | ---: |
| 1 | 8.55% | 21.85% |
| 3 | 8.50% | 15.30% |
| 5 | 7.90% | 11.55% |
| 7 | 8.20% | 10.75% |
| 9 | 8.70% | 10.95% |
| 11 | 9.15% | 10.95% |

With one neighbor, a flipped label controls the entire vote. At seven neighbors the corruption penalty falls from 13.30 to **2.55 percentage points**. Larger neighborhoods also include more distant examples. That trade-off is visible on clean labels, where the lowest error on these ten draws occurs at five neighbors.

## Vary the initialization, select on validation

Train a 784 → 500 → 10 ReLU classifier with Adam on all ten digit classes. Reserve 10,000 examples from the official training set for validation, leaving 50,000 for learning. Each seed controls both initial weights and shuffled minibatches. Save the weights at the lowest validation error and evaluate that checkpoint once on the official test set. [Independent-seed runner](src/seed_sweep.py)

| Seed | Selected epoch (of 20) | Validation error | Test error |
| ---: | ---: | ---: | ---: |
| 0 | 19 | 1.95% | 1.76% |
| 1 | 18 | 2.00% | 1.82% |
| 2 | 20 | 1.89% | 1.62% |
| 3 | 17 | 2.00% | 1.89% |
| 4 | 20 | 1.95% | 1.72% |

Across these five independent runs the mean test error was **1.762%**, with a sample standard deviation of **0.102 percentage points**. The lowest validation error and the lowest test error occurred on seed 2. All epochs were selected before looking at test error.

![Earlier validation and test trajectories during training](assets/original-seed-sweep.png)

The historical figure follows a loop that carried training state between seeds. The table above uses separate model and optimizer instances. Its spread answers the seed-sensitivity question for this architecture, split and epoch budget.

## Hidden features and model choice

The earlier exploration also searched four hidden widths (200–500), three batch sizes (100–300) and four learning rates (0.0001–0.01). The settings giving the lowest validation and test errors differed. The two t-SNE plots below use the same color for a given digit. The pixel representation shows substantial mixing around the center. Projecting the trained hidden features gives several classes more distinct neighborhoods. The axes belong to separate embeddings, so a coordinate on the left has no numerical correspondence on the right.

![Two original t-SNE projections colored by digit, from input pixels and from the trained hidden layer](assets/digit-embeddings.png)

## Run

```bash
python -m pip install -r requirements.txt
python src/neighbors.py
python src/seed_sweep.py --epochs 20 --seeds 0 1 2 3 4
```

Both commands download MNIST through torchvision on first use.
