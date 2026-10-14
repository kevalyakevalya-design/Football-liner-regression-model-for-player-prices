# Understanding the extracted LLM: model.py

This guide explains the components in `football_value/llm/model.py` and the
nearby training helpers. Read it alongside the source in VS Code.

The model is a **causal, decoder-only transformer**: it receives token IDs and
scores possible next tokens. Repeating this prediction generates a sequence.
Constructing the model initializes weights; useful language behavior requires
trained weights and a matching tokenizer.

**Player valuations currently come from `baseline.py`.** The LLM is separate
and has not been connected to the valuation pipeline or trained for football.

## Where the code came from

The completed attention, normalization, activation, feed-forward, transformer,
GPT, and generation code was extracted from your `MyServentDipV4.py`. That file
attributes adapted book code to Sebastian Raschka under Apache 2.0. The project
retains the attribution and license.

Placeholder classes, teaching demonstrations, automatic downloads, package
installation commands, and TensorFlow conversion were excluded. Useful classes
were moved out of `main()` so other scripts can import them. Configuration and
input checks were added, and generation was made safer at very small positive
temperatures. The separate `training.py` helpers were written for this project.
Importing the package does not start training or download model weights.

## The basic concepts

PyTorch's `nn.Module` represents a network component. Its `__init__` creates
layers and registers parameters; `forward` applies those layers. Calling
`model(tokens)` invokes `forward` using PyTorch's normal machinery.

A tensor is a multidimensional array. This guide uses:

| Symbol | Meaning |
|---|---|
| B | Number of sequences in a batch |
| T | Tokens per sequence |
| E | Embedding width: features representing each token |
| H | Attention heads |
| D | Features per head: E/H in this GPT |
| V | Vocabulary size |
| C | Maximum context length |

An input `[B,T]` becomes representations `[B,T,E]` and output scores `[B,T,V]`.
For example, `[2,8,16]` means two sequences, eight positions, sixteen features.

`model.train()` enables dropout, which randomly drops some values during
training. `model.eval()` disables dropout. Neither updates weights or disables
gradients. `torch.no_grad()` separately disables gradient recording for inference.

## Configuration and validate_config(cfg)

`GPTModel` expects exactly these seven settings:

| Setting | Purpose |
|---|---|
| `vocab_size` | Number of possible token IDs |
| `context_length` | Maximum input length and number of position embeddings |
| `emb_dim` | Width of each token representation |
| `n_heads` | Number of attention heads |
| `n_layers` | Number of transformer blocks |
| `drop_rate` | Dropout fraction during training |
| `qkv_bias` | Include bias in query, key, and value projections |

`validate_config` rejects missing or extra keys. Sizes must be positive Python
integers, with booleans rejected. `emb_dim` must divide evenly by `n_heads`;
16 features and four heads give four features per head. Dropout must be numeric
in `[0,1)`, and `qkv_bias` must be boolean. Lower-level components assume a
validated configuration. Editing the dictionary afterward does not resize layers.

## MultiHeadAttention

Attention mixes information from the current token and earlier tokens. Heads
learn different patterns; their roles are not assigned manually.

`__init__(d_in, d_out, context_length, dropout, num_heads, qkv_bias=False)`
creates three learned linear projections:

- `W_query`: what information a token seeks.
- `W_key`: features used to judge another token's relevance.
- `W_value`: information to combine using the resulting attention weights.

`d_out` must divide evenly across the heads. In this GPT, `d_in=d_out=E`.
`out_proj` mixes the combined head outputs and has a bias even when
`qkv_bias=False`. The causal mask is a registered buffer: it moves with the
model and appears in checkpoints, but the optimizer does not train it.

`forward(x)` performs this sequence:

```text
Input                         [B,T,E]
Query/key/value projections    [B,T,E]
Split and transpose heads     [B,H,T,D]
Query @ transposed key         [B,H,T,T]
Mask future positions, scale, softmax, dropout
Attention weights @ values    [B,H,T,D]
Combine heads, output project [B,T,E]
```

The core calculation per head is:

```text
attention(Q,K,V) = softmax(mask(Q @ K.T) / sqrt(D)) @ V
```

`@` means matrix multiplication. Future-token scores become negative infinity,
so softmax assigns them zero weight. The current position remains visible.
Dividing by `sqrt(D)` controls score magnitude. Softmax turns scores into
nonnegative weights summing to one before dropout; after dropout, a realized
row need not sum to one.

`view` separates head dimensions; `transpose` swaps axes. After recombining
heads, `contiguous()` gives `view` a suitable memory layout.

## LayerNorm

`__init__(emb_dim)` creates trainable `scale` and `shift` vectors, initialized
to ones and zeros, and sets `eps=1e-5`.

`forward(x)` normalizes each token's feature vector independently:

```text
output = scale * (x - mean) / sqrt(variance + eps) + shift
```

Mean and variance are computed over the last axis, E, using population variance
(`unbiased=False`). `keepdim=True` retains a size-one axis for broadcasting.
The small epsilon prevents division by zero. Shape stays `[B,T,E]`; neither
other tokens nor other batch items enter a token's normalization.

## GELU

The constructor registers no parameters. `forward(x)` applies a smooth nonlinear
activation independently to each element:

```text
GELU(x) ≈ 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x³)))
```

It preserves shape. The nonlinearity lets the network learn relationships that
a succession of linear transformations alone cannot express.

## FeedForward

The constructor creates an `nn.Sequential` chain. `forward(x)` runs:

```text
[B,T,E] → Linear(E,4E) → GELU → Linear(4E,E) → [B,T,E]
```

Both linear layers have biases. Expansion allows richer transformations before
returning to embedding width. Weights are shared across positions; this module
transforms each token independently, while attention mixes information between
tokens.

## TransformerBlock

The constructor combines attention, feed-forward layers, two separate layer
normalizations, and dropout. `forward(x)` uses normalization before each sublayer:

```text
x1 = x  + dropout(attention(norm1(x)))
x2 = x1 + dropout(feed_forward(norm2(x1)))
```

Adding the original representation is a **residual connection**. It provides a
direct route for information and gradients through the block. Both sublayers
preserve `[B,T,E]`, so blocks can be stacked. The dropout module is reused,
but each training call samples a new mask.

## GPTModel

The constructor validates and copies the configuration, then creates:

| Attribute | Role |
|---|---|
| `tok_emb` | Maps token IDs to vectors; table `[V,E]` |
| `pos_emb` | Maps positions to vectors; table `[C,E]` |
| `drop_emb` | Dropout after adding embeddings |
| `trf_blocks` | Stack of transformer blocks |
| `final_norm` | Normalizes the stack's output |
| `out_head` | Projects E features to V scores, without bias |

Token embeddings and output weights are separate; they are not tied.

`forward(in_idx)` requires a nonempty `[B,T]` tensor of `torch.long` IDs with
`T≤C`. IDs must be from zero to `V-1`, and tokens and model must use compatible
devices. It adds token embeddings to position embeddings, broadcasts positions
across the batch, applies dropout and blocks, then normalization and projection.

The result `[B,T,V]` contains **logits**, unrestricted scores rather than
probabilities. Every position predicts its following token. Training uses all
positions; generation uses the final position.

## generate

```python
generate(model, idx, max_new_tokens, context_size,
         temperature=0.0, top_k=None, eos_id=None)
```

`idx` is a nonempty batch of starting IDs. `max_new_tokens` counts additions;
`context_size` controls how many recent tokens the model sees and is capped at
its configured capacity. Generation validates lengths, finite nonnegative
temperature, and any vocabulary bounds for `top_k` or `eos_id`.

The function switches to evaluation mode and disables gradients. Each iteration
crops the recent context, computes the final logits, selects one token, and
appends it. It restores the original model mode afterward, including on errors.
The returned tensor includes the full prompt, even when that prompt was cropped
for prediction.

- **Temperature zero:** choose the largest score with `argmax`.
- **Positive temperature:** sample from `softmax(logits/temperature)`. Lower
  values concentrate probabilities. Scores are centered before scaling and the
  divisor is bounded away from zero to avoid numerical problems.
- **Top-k:** discard scores below the kth-largest threshold. Boundary ties can
  leave more than k candidates.
- **EOS:** finish rows when they generate the end-of-sequence ID. Finished rows
  receive repeated EOS while others continue. Stop when all finish or the limit
  is reached. EOS already present in the prompt does not trigger stopping.

At full length, output shape is `[B,prompt_length+max_new_tokens]`.

## Training helpers in training.py

**`TokenDataset`** creates full windows from a one-dimensional nonnegative
int64 stream. With context four, `[0,1,2,3]` is an input and `[1,2,3,4]` its
shifted target. `stride` controls window spacing and defaults to context length.
The constructor clones the stream; `__len__` counts windows and `__getitem__`
returns an input/target pair. Incomplete windows are excluded. Split documents
into training and validation first to avoid overlap leaking between sets.

**`train_epoch`** enables training, moves batches to the device, clears gradients,
computes next-token cross entropy, runs backpropagation, clips the gradient norm,
and updates weights using the supplied optimizer. Cross entropy receives raw
logits reshaped to `[B*T,V]` and integer targets `[B*T]`. The return is a
token-weighted mean loss while weights were changing. Move the model to the
device before creating the optimizer.

**`evaluate_loss`** computes token-weighted cross entropy with dropout and
gradients disabled, then restores the previous mode. Empty loaders and nonfinite
losses raise errors. Text loss does not measure valuation accuracy or factuality.

**`save_checkpoint`** writes format version, architecture, tokenizer label, and
CPU copies of weights/buffers. **`load_checkpoint`** uses `weights_only=True`,
checks the version, reconstructs the model, loads strictly, moves devices, and
returns `(model, tokenizer_name)` in evaluation mode. The label does not restore
the tokenizer. Optimizer, epoch, and random-generator states are not saved, so
this is not an exact training-resume checkpoint.

**`get_gpt2_tokenizer`** optionally obtains tiktoken's GPT-2 encoding, which may
download encoding data on first use. Set vocabulary size to `tokenizer.n_vocab`.
This helper loads neither GPT-2 weights nor language knowledge.

## One complete tiny example

Run from the project directory with the LLM dependencies installed. This uses
synthetic IDs, so no tokenizer download is needed.

```python
import torch
from torch.utils.data import DataLoader
from football_value.llm import GPTModel, generate
from football_value.llm.training import (
    TokenDataset, train_epoch, evaluate_loss, save_checkpoint, load_checkpoint,
)

torch.manual_seed(7)
config = dict(vocab_size=16, context_length=8, emb_dim=16,
              n_heads=4, n_layers=2, drop_rate=0.1, qkv_bias=False)
model = GPTModel(config).to("cpu")
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
train_loader = DataLoader(TokenDataset(torch.ones(65, dtype=torch.long), 8),
                          batch_size=4, shuffle=True)
valid_loader = DataLoader(TokenDataset(torch.ones(33, dtype=torch.long), 8),
                          batch_size=4)

for epoch in range(3):
    training_loss = train_epoch(model, train_loader, optimizer)
    print(epoch + 1, training_loss, evaluate_loss(model, valid_loader))

prompt = torch.tensor([[1, 1, 1, 1]], dtype=torch.long)
model.eval()
with torch.no_grad():
    print(model(prompt).shape)  # torch.Size([1, 4, 16])
print(generate(model, prompt, 4, 8).shape)  # torch.Size([1, 8])
save_checkpoint(model, "runs/guide/tiny.pth", "synthetic-token-ids")
restored, tokenizer_name = load_checkpoint("runs/guide/tiny.pth")
print(tokenizer_name)
```

Learning repeated token 1 checks training mechanics; it does not establish
language understanding or football reasoning. The IDs have no supplied text
mapping.

## Troubleshooting and limits

For shape errors, supply a nonempty batch of `torch.long` IDs. For embedding
errors, check vocabulary bounds. Direct forward inputs must fit the context;
generation handles cropping. Keep model and tokens on the same device. Load
checkpoints using the architecture and tokenizer that produced them.

This model has learned absolute positions, no padding mask, and no key/value
cache. Generation resets positions for each cropped window and recomputes it
at every step. Batch sequences must genuinely have equal lengths because
padding would be treated as visible input. Attention storage grows with T².

There are no pretrained weights, instruction tuning, or football data access
included. Future explanation training would need verified statistics, baseline
estimates, supporting factors, and factuality evaluation. Current explanations
come from the baseline's deterministic contribution reports. Small CPU checks
and source-equivalence results are recorded in `VERIFICATION.md`; they do not
establish correctness for every future use.
