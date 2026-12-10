# GPT from scratch

Rebuilding a character-level GPT in PyTorch from first principles to sharpen my understanding of transformer internals, following Andrej Karpathy's "Let's build GPT" and writing up each step in my own words.

**Status:** in progress. Data loading, the character tokenizer and tensor encoding are done. Next up are batching, a bigram baseline and then self-attention.

## Why
I've covered transformers before, but the work I'm moving towards (backend AI engineering and LLM inference) needs a solid grip on what happens inside the model: how tokens become tensors, how attention scales with context length, and where the memory and compute go. Rebuilding one from scratch is the quickest way to find and close any gaps. The notes focus on the why behind each step, for example the trade-off between vocabulary size and sequence length, and why tensors are stored as one contiguous buffer.

## Contents
- `gpt.ipynb`: the code, built up step by step
- `NOTES.md`: my notes for each step

## Roadmap
- [x] Load and explore the data (tiny Shakespeare)
- [x] Character-level tokenizer (encode/decode)
- [x] Encode the dataset as a tensor, 90/10 train/val split
- [ ] Batching with `get_batch`
- [ ] Bigram language model baseline
- [ ] Self-attention and multi-head attention
- [ ] Full transformer block, training loop and text generation

## Running
```bash
pip install -r requirements.txt
mkdir -p data
curl -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
jupyter notebook gpt.ipynb
```
