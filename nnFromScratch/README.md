# Neural network from scratch (NumPy)

A two-layer neural network that classifies MNIST digits, written with only NumPy: no PyTorch, no autograd. I'm building it alongside the GPT in this repo so that backpropagation stops being a black box. Once I've written the gradients by hand, `loss.backward()` is a shortcut I understand rather than magic.

**Architecture:** 784 pixels → 10 hidden units (ReLU) → 10 outputs (softmax)

## Progress

- [x] Load MNIST and scale pixels to 0–1
- [x] Forward propagation: `init_params`, `relu`, `softmax`, `forward_prop`
- [ ] Backpropagation: `one_hot`, `backward_prop`
- [ ] Gradient descent and training loop
- [ ] Test-set accuracy

## Run it

From the repo root, with the venv activated:

```powershell
pip install -r requirements.txt
```

Then open `nn_from_scratch.ipynb` and run all cells. The first run downloads MNIST into `data/` next to the notebook. It's git-ignored, so it never gets committed. `torchvision` is only used for that download; the network itself is pure NumPy.

## Conventions

- One image per **row**: `X` is `(n, 784)`, and every layer computes `X @ W + b`.
- Weights are `(inputs, neurons)` and biases are `(1, neurons)`, broadcast across the batch.
- Weights and biases start uniform in [-0.5, 0.5).
- Softmax subtracts each row's max before `np.exp`, which keeps it numerically stable.

The notebook explains the maths for each step, with the shapes at every layer.
