# Part B Stage 3: Neural-network challenger

## Architecture

Input 31 -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1. He initialisation on the linear layers.

Parameters: 4353 by formula, 4353 by library (equal).

Loss: binary cross-entropy with logits, positive-class weight 14.28. Optimiser: Adam. Batches of 256. Validation: 20% of training data, stratified, seed 42.

## Training log

| epoch | train loss | val PR AUC | learning rate |
|---|---|---|---|
| 1 | 1.3418 | 0.1725 | 0.001000 |
| 2 | 1.1872 | 0.2038 | 0.001000 |
| 3 | 1.1346 | 0.2248 | 0.001000 |
| 4 | 1.0982 | 0.2388 | 0.001000 |
| 5 | 1.0666 | 0.2530 | 0.001000 |
| 6 | 1.0384 | 0.2707 | 0.001000 |
| 7 | 1.0199 | 0.2728 | 0.001000 |
| 8 | 0.9968 | 0.2779 | 0.001000 |
| 9 | 0.9807 | 0.2828 | 0.001000 |
| 10 | 0.9667 | 0.2831 | 0.001000 |
| 11 | 0.9571 | 0.2901 | 0.001000 |
| 12 | 0.9420 | 0.2840 | 0.001000 |
| 13 | 0.9250 | 0.2936 | 0.001000 |
| 14 | 0.9138 | 0.2907 | 0.001000 |
| 15 | 0.9038 | 0.2867 | 0.001000 |
| 16 | 0.8953 | 0.2800 | 0.001000 |
| 17 | 0.8783 | 0.2908 | 0.001000 |
| 18 | 0.8632 | 0.2831 | 0.000500 |
| 19 | 0.8579 | 0.2838 | 0.000500 |
| 20 | 0.8518 | 0.2838 | 0.000500 |
| 21 | 0.8476 | 0.2760 | 0.000500 |

Early stopping triggered at epoch 21; best weights are from epoch 13. The reload check passed.

## Test comparison

Each threshold was chosen by cost on training-side data only.

| model | threshold | PR AUC | recall | precision | cost per 1,000 (INR) |
|---|---|---|---|---|---|
| Stage 2 logistic regression | 0.10 | 0.3319 | 0.5796 | 0.2087 | 5474 |
| Neural network | 0.63 | 0.2786 | 0.5414 | 0.2033 | 5700 |

## Recommendation

Serve the logistic regression. On the test set logistic regression has PR AUC 0.332 and costs INR 5474 per 1,000 orders; the network has 0.279 and INR 5700. The network does not show a clear enough gain. Logistic regression has readable coefficients, needs no PyTorch in production and is cheaper to run and retrain.
