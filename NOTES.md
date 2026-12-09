# GPT from scratch: notes

My notes building a char-level GPT, following Karpathy's "Let's build GPT". One section per step, in my own words.

Data: tiny Shakespeare ([link](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt))

## 1. Data: load + explore

- We load the data
- we get the set of all the data in this text, so we have a unique group of all chars, then we convert it into a list, from which we can sort the specific list itself.
- We then get the length of that list which gives us that vocab size.
- We can view the speciifc letters themselves in this dict using a arbitrary join on all the chars in the dict with an empty string.

## 2. Tokenizer: encode/decode

- Given we're building a character level language model, we'll be changing individual chars into integers, when we encode any sort of text, we create an embedding - this is our encoder, then we also decode it using the opposite key/value pairs , therefore, giving our original value back.
- Something that was mentioned was the trade off. **how many different tokens exist** vs **how many tokens a sentence takes.**
- A bigger vocab means each token can stand for a longer piece of text (instead of chars like what we're doing). More text per token means fewer tokens per sentence. A big vocab means a bigger embedding table and output layer, so more parameters.

**Why it matters:**

* Short sequences mean the model sees more text within its context window (`block_size`).
* A big vocab means a bigger embedding table and output layer, so more parameters.

- We will aim to utulise the pytorch library, specifically the torch.tendor. We'll create a data tensor utilise the torch.tensor (encode(text), dtype=torch.long))


## 3. Train/val split

Given we are building a model we need data to train, then data to validate our results on. This helps us understand how much our model is over- and underfitting. Split is 90/10: first 90% train, last 10% val, no shuffle, so val is unseen continuous text.

A block of block_size+1 chars holds block_size training examples. For context x[:t+1], the target is x[t+1]. Example: in 'First', given 'F' predict 'i', given 'Fi' predict 'r', and so on. This teaches the model to predict with anywhere from 1 to block_size chars of context.

### Side note: why a tensor?

A Python list is a list of pointers, and each pointer leads to a separate number object scattered somewhere in memory. A tensor has its data stored in one buffer: a raw stretch of memory where the numbers sit side by side. The dtype decides how big each number is. Our data is torch.long (a 64-bit integer), so each number takes 8 bytes. To find element i, it's just start + i × 8 bytes. Pure arithmetic, which is why it's fast and can be shipped to a GPU. Slicing (data[i:i+8]) doesn't copy anything. It just points into the same buffer.


## 4. Batching: get_batch
