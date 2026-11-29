# Which perturbations change a digit classifier's answer?

## The problem

A mislabeled training image and a different random initialization perturb a classifier in different ways. Two MNIST experiments measure their effects separately. In the first, the images and distances stay fixed while training labels change. In the second, the labels and data split stay fixed while a neural network is freshly initialized and trained for each seed.

The first question concerns the reliability of a labeled reference collection. When a handful of examples have incorrect labels, does the closest visual match still make a good decision, or is it better to consult several nearby examples? The second question concerns a learned decision function. If the training procedure starts again from a new random state, how different a test error should one expect from the selected model?

The experiments use separate populations and error denominators. The neighbor study draws small four-class samples so the same query can be classified twice with a controlled label perturbation. The neural study uses the full ten-class task and a fixed validation set. Their error rates describe different prediction problems. Their common purpose is to measure sensitivity while keeping the other parts of the comparison stable.

## Design of the paired and independent experiments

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

### What a paired comparison controls

For a single trial, the distance matrix has 200 query rows and 200 reference columns. The implementation evaluates squared Euclidean distances using dot products and row-wise squared norms. Taking the square root would leave the rankings unchanged. The twelve error estimates in a trial reuse the same matrix across six neighborhood sizes under two label conditions. Sampling a fresh test set for the noisy arm would confound the effect of the changed labels with the difficulty of the new images.

Because the training draw is randomized first, taking its first thirty positions selects thirty distinct reference images for relabeling. Each replacement is drawn from the other three allowed digits, which ensures every selected label actually changes. Equal distances retain their order in the reference draw. A vote tie is resolved in favor of the first tied class encountered in neighbor order. Odd k does not eliminate all possible ties when four classes participate. Five neighbors can split 2–2–1.

At k = 1 the difference between clean and noisy error corresponds to **266 additional mistakes across 2,000 query decisions**. At k = 7 the corresponding difference is **51**. Those totals summarize ten paired samples of 200. The official test collection can contribute the same image to more than one trial, so those 2,000 decisions need not be 2,000 distinct handwritten digits.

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

### Why the selected checkpoint matters

A training epoch here uses 500 minibatches of 100 examples. Flattening each image yields 784 intensity values, the first affine map produces 500 hidden features, and ReLU gates them before the output layer assigns ten logits. The training objective is cross entropy, but the checkpoint comparison counts misclassified images. A model can improve its probabilities on already-correct digits and reduce its loss without changing its classification error.

The validation split is drawn once with seed 42 outside the per-seed loop. A strictly lower validation error replaces the saved weights. A later tie therefore keeps the earlier checkpoint. Because the five selected epochs range from 17 to 20, evaluating only the final state would change the selection rule for several seeds. Restoring the saved weights before the single test evaluation makes the reported pair of validation and test scores refer to the same model.

On the 10,000-image test set, the gap between 1.62% and 1.89% corresponds to 27 images in the *number* of mistakes. Two models with the same error rate could still disagree about which individual images they misclassify. The table measures variation of aggregate performance, and a per-image agreement study would need to retain the prediction vector from every seed.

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
