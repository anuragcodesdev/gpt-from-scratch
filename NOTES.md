# GPT from Scratch: Engineering Notes

A character-level, decoder-only transformer built from first principles in PyTorch, following Karpathy's "Let's build GPT". The end goal is to train it on synthetic incident reports. Each section records what was built, why, and the tensor shapes involved.

**Dataset:** [tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) (~1.1M chars). Not committed, see `.gitignore`.

---

## 1. Data: load + explore

**What:** Read the raw corpus into a string `text` and derive the vocabulary as the sorted set of unique characters.  
**Why:** At character level, the vocabulary is just every distinct char in the corpus. Sorting gives a deterministic id assignment.  
**Shapes:** `text: str (~1.1M)` · `chars: list[str]` · `vocab_size = 65`

## 2. Tokenizer: encode / decode

**What:** Two lookup tables, `ch_to_int` and `int_to_ch`. `encode` maps a string to a list of ids, and `decode` maps them back losslessly.  
**Why:** Models operate on integers, not characters.  
**Design trade-off:** vocab size vs sequence length.

- Char-level (65 tokens): tiny embedding table, but long sequences, so less text fits in the context window (`block_size`).
- Subword BPE (GPT-2: ~50k tokens): short sequences, but a large embedding table and output layer, so more parameters.
- Char-level was chosen here for simplicity and easy debugging.

**Gotcha:** encoding ≠ embedding. Encoding is a fixed char → id lookup. An embedding is a *learned* vector per id (`nn.Embedding`), introduced in the model.

## 3. Tensor + train/val split

**What:** `data = torch.tensor(encode(text), dtype=torch.long)`. The first 90% is `train_data` and the last 10% is `val_data`, with no shuffle.  
**Why:** The contiguous split means validation is unseen, continuous text, so the val loss exposes overfitting.  
**Shapes:** `data: (N,) torch.long` · `train_data: (0.9N,)` · `val_data: (0.1N,)`

**Context/target framing:** a chunk of `block_size + 1` tokens holds `block_size` training examples. For context `x[:t+1]`, the target is `x[t+1]`. For example, in "First": F → i, Fi → r, Fir → s… This trains the model to predict from 1 up to `block_size` tokens of context.

### Why a tensor, not a list

- A Python list is an array of pointers to separately allocated int objects (~28 B each) scattered through memory.
- A tensor is a small header (`shape`, `strides`, `dtype`, `device`) plus **one contiguous storage buffer** of raw values.
- `dtype` sets the element size: `torch.long` is int64, so 8 bytes per element. Element `i` lives at `base + i × 8`, which is pure pointer arithmetic.
- That gives vectorised C++/CUDA kernels, a single-copy transfer to GPU (`.to('cuda')`), and zero-copy slicing (`data[i:i+8]` is a new view over the same buffer).
- `torch.long` is needed because token ids index into the embedding table.

## 4. Batching: `get_batch`

**What:** Sample `batch_size` independent chunks of `block_size` tokens from the chosen split and stack them into input and target tensors.  
**Why:** Training on many independent sequences at once keeps the GPU busy. Each chunk is processed in parallel and never sees the others. `block_size` is the maximum context length the model can condition on.  
**How:**

- `ix = torch.randint(len(data) - block_size, (batch_size,))` draws random start positions. The upper bound `len(data) - block_size` guarantees that `i + block_size + 1` never runs past the end of the data.
- `x = data[i : i+block_size]` and `y = data[i+1 : i+block_size+1]`, so `y` is `x` shifted left by one.
- Each row therefore packs `block_size` (8) training examples: position `t` of `y` is the target for context `x[:t+1]`.
  
**Shapes:** `xb, yb: (batch_size, block_size) = (4, 8)` · 4 × 8 = 32 next-token examples per batch.

## 5. BigramLanguageModel

**What is a bigram?** A bigram model predicts the next token from the current token alone. It has no memory of anything earlier in the sequence. It is the simplest possible language model and a baseline for everything that follows: tokens do not yet communicate with each other, which is exactly what attention will add.

### The module

- The model subclasses `nn.Module`, PyTorch's base class for anything with learnable parameters. `super().__init__()` runs the parent constructor, which sets up the parameter registry so that `model.parameters()` and the optimiser can find the weights.
- `forward` is not an arbitrary name. `model(idx)` calls `nn.Module.__call__`, which calls `forward(idx)` (plus any hooks).
- The only layer is `self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)`, a `(65, 65)` matrix initialised with random `float32` values.

### Forward pass: a lookup

- `idx` is a `(B, T)` tensor of token ids. `B` is the batch dimension and `T` is the time (position) dimension.
- `self.token_embedding_table(idx)` replaces every id with its row of the table. Token 24 returns row 24: 65 scores, one for each possible next character.
- The result is `logits: (B, T, C) = (4, 8, 65)`, where `C` (channels) is `vocab_size`.
- **Logits** are raw, unnormalised scores. Higher means "more likely to come next", but they are not probabilities yet.
- The lookup itself does not learn anything. Learning comes from the loss and backpropagation adjusting the values in the table.

### Loss: softmax + cross-entropy

- **Softmax** turns logits into a probability distribution: `p_i = e^(z_i) / Σ_j e^(z_j)`.
- **Cross-entropy** is the negative log of the probability assigned to the correct next character, averaged over all predictions: `loss = −mean(log p_target)`.
- `F.cross_entropy` expects `(N, C)` logits and `(N,)` targets, so the tensors are reshaped: `logits.view(B*T, C)` → `(32, 65)` and `targets.view(B*T)` → `(32,)`. This treats the batch as 32 independent next-character predictions.
- **Sanity check:** an untrained model should be close to uniform, so the expected initial loss is `−ln(1/65) ≈ 4.17`. A starting loss far above that means the initialisation is confidently wrong.

### Worked example

Three-character vocab `[a, b, c]`, logits `[2, 1, 0]`, correct next character `b`:

| Step | Value |
|---|---|
| Softmax | `[0.67, 0.24, 0.09]` |
| Loss | `−ln(0.2447) ≈ 1.41` |
| Gradient w.r.t. logits | `probs − one_hot = [0.67, −0.76, 0.09]` |

The gradient pushes the logit for `b` up (negative gradient) and the logits for `a` and `c` down, in proportion to how much probability they wrongly received.

### Training loop

```python
logits, loss = model(xb, yb)          # forward
optimizer.zero_grad(set_to_none=True) # clear old gradients (they accumulate by default)
loss.backward()                       # backprop: d(loss)/d(param) for every parameter
optimizer.step()                      # update the parameters
```

- For softmax followed by cross-entropy, the gradient with respect to the logits simplifies to `probs − one_hot(target)`.
- Gradient descent updates every parameter as `new = old − lr · grad`. The gradient points uphill (towards higher loss), so subtracting it steps downhill.
- Only the rows of the embedding table that appeared in the batch receive a gradient in each step.

### Train vs validation loss

Training loss measures fit on the data the model updates on. Validation loss on the held-out 10% measures generalisation. Validation loss rising while training loss keeps falling is the signal of overfitting.
