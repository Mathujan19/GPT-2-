# GPT-2 from Scratch (TensorFlow / Keras)

A from-scratch implementation of the **GPT-2 (small, ~124M-parameter) architecture** using TensorFlow/Keras subclassed layers. The project is a learning exercise that builds the decoder-only Transformer one component at a time.

## Architecture

```
Token IDs ──► Token Embedding ─┐
                               ├─► (+) ──► N × TransformerBlock ──► LayerNorm ──► Dense(vocab) ──► Logits
Position IDs ─► Pos Embedding ─┘
```

| Component | Description |
|---|---|
| `MultiHeadSelfAttention` | Q/K/V projections, head splitting, scaled dot-product attention, optional additive mask (`-1e9`), output projection |
| `FeedForwardNetwork` | `Dense(dff, gelu)` → `Dense(embed_dim)` |
| `TransformerBlock` | Attention + FFN, each with dropout, a residual connection and LayerNorm |
| `GPT2` | Token + learned positional embeddings, stack of blocks, final LayerNorm, linear head over the vocabulary, causal mask |

### Default hyperparameters (GPT-2 small)

| Parameter | Value |
|---|---|
| `vocab_size` | 50257 |
| `max_length` | 1024 |
| `embed_dim` | 768 |
| `num_heads` | 12 |
| `num_layers` | 12 |
| `dff` | 4 × `embed_dim` (3072) |
| `dropout_rate` | 0.1 |

## Project structure

| File | Purpose |
|---|---|
| `model.ipynb` | Notebook with all model definitions and a model-summary cell |
| `gpt2.py` | Python module for the model (currently empty) |
| `requirement.txt` | Python dependencies |

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirement.txt
```

Requirements: `numpy>=1.26,<2.0`, `tensorflow>=2.16.1,<2.17`, `ipykernel`. Python 3.12 was used.

## Usage

Open `model.ipynb`, run the cells in order (imports → attention → feed-forward → transformer block → GPT2), then build the model:

```python
VOCAB_SIZE = 50257
MAX_LENGTH = 1024

inputs = tf.keras.Input(shape=(MAX_LENGTH,), dtype=tf.int32)
outputs = GPT2(vocab_size=VOCAB_SIZE, max_length=MAX_LENGTH)(inputs)
gpt2 = Model(inputs, outputs)
gpt2.summary()
```

## Status / Roadmap

- [x] Multi-head self-attention
- [x] Feed-forward network
- [x] Transformer block
- [x] GPT-2 model with causal mask
- [ ] Tie output layer to token embedding weights (reduces ~163M to ~124M parameters)
- [ ] Data pipeline and tokenizer (GPT-2 BPE)
- [ ] Training loop and loss
- [ ] Text generation (sampling, top-k / top-p)
- [ ] Load pretrained GPT-2 weights

## Notes

- The causal mask is passed as `1 - lower_triangular`, so masked positions get `-1e9` before softmax.
- Positional embeddings are learned, as in the original GPT-2.

## References

- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2)
- Vaswani et al., *Attention Is All You Need*
</Content>
</invoke>
