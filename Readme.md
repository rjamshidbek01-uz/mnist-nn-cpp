# MNIST Digit Classifier — Neural Network from Scratch in C++

A fully-connected neural network for handwritten digit classification, implemented from scratch in C++ with **no ML libraries** — the forward pass, backpropagation, and gradient descent are all hand-written.

**Test accuracy: 96.67%** on the MNIST test set (10,000 held-out images).

## Why from scratch

This project was built to actually understand what's happening inside a neural network, not just call a framework. Every gradient in the backward pass is derived from the chain rule and implemented by hand — no autograd, no PyTorch/TensorFlow.

## Architecture

```
Input: 784 (28x28 flattened, grayscale pixel intensities scaled to [0,1])
   -> Hidden layer: 128 neurons, ReLU activation
   -> Output layer: 10 neurons, softmax activation
```

- **Loss:** cross-entropy
- **Output:** probability distribution over digits 0-9; the highest-probability class is the prediction
- **Weight initialization:** He initialization (`stddev = sqrt(2 / fan_in)`), suited for ReLU layers
- **Optimizer:** plain stochastic gradient descent, one example at a time

## How it works

1. Each MNIST image (28x28 grayscale) is flattened into a 784-value vector and normalized to `[0, 1]`.
2. The hidden layer computes a weighted sum of all 784 inputs per neuron, then applies ReLU.
3. The output layer computes a weighted sum of the 128 hidden activations per neuron, producing 10 raw scores (logits) — no activation yet.
4. Softmax converts the 10 logits into a probability distribution that sums to 1.
5. The index of the highest probability is the predicted digit.

Training runs the same computation forward, computes cross-entropy loss against the true label, then backpropagates the gradient through both layers (using the derived closed-form softmax + cross-entropy gradient `p - y`), and updates every weight and bias via gradient descent.

## Results

| Metric | Value |
|---|---|
| Training accuracy (final epoch) | ~99.9% |
| Test accuracy (held-out, 10,000 images) | 96.67% |

The gap between training and test accuracy indicates some overfitting, expected from a network with no regularization trained for multiple epochs. Possible future improvements: L2 regularization, early stopping, or a smaller hidden layer.

## Dataset

Uses the standard [MNIST dataset](http://yann.lecun.com/exdb/mnist/) — 60,000 training images and 10,000 test images of handwritten digits (28x28 grayscale). The 4 `.idx` files (`train-images.idx3-ubyte`, `train-labels.idx1-ubyte`, `t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`) are not included in this repo (large binary files) — download them from the link above or a mirror (e.g. Kaggle) and place them alongside the source file.

## Build and run

```bash
g++ -O2 -std=c++17 mnist_nn.cpp -o mnist_nn
./mnist_nn
```

Update the file paths at the top of `main()` to point to wherever you've placed the 4 MNIST files.

## What's implemented from scratch

- Big-endian binary file parsing for the MNIST `.idx` format
- Dense (fully-connected) layer forward pass
- ReLU and softmax activations
- Cross-entropy loss
- Full backpropagation, including the multivariable chain rule (gradients summed correctly when a value feeds into multiple downstream neurons)
- He weight initialization
- Stochastic gradient descent

## Notes

Built as a learning project to deeply understand backpropagation and neural network internals — every formula in the code was derived and understood before being implemented, not copied from a reference. AI assistance was used for pair-programming, working through calculus derivations, and debugging.
