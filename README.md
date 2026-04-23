# ATML Lab 7 — Encoder-Decoder with Attention

> **Advanced Topics in Machine Learning · Lab 7**  
> Implementation of two attention-based encoder-decoder architectures:  
> (1) Seq2Seq for text sequences, and (2) Image Captioning with spatial attention over CNN features.

---

## 📁 Repository structure

```
.
├── seq2seq_model.py       # Seq2Seq model: Encoder, Attention, Decoder, Seq2Seq
├── caption_model.py       # Image captioning: ImageEncoder, CaptionAttention, CaptionDecoder
├── index.html             # Frontend dashboard (browser demo)
└── README.md
```

---

## 🚀 How to run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/atml-lab7.git
cd atml-lab7
```

### 2. Set up a virtual environment (recommended)

```bash
# Create and activate virtual environment
python3 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install torch torchvision
```

> **GPU support:** If you have a CUDA-capable GPU, install the CUDA build instead:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

### 4. Verify the models run correctly

**Test Seq2Seq:**

```bash
python3 - <<'EOF'
import torch
from seq2seq_model import Encoder, Decoder, Seq2Seq

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

enc = Encoder(input_size=1000, emb_dim=256, hid_dim=512, n_layers=2, dropout=0.5).to(device)
dec = Decoder(output_size=1000, emb_dim=256, hid_dim=512, n_layers=2, dropout=0.5).to(device)
model = Seq2Seq(enc, dec, device).to(device)

src = torch.randint(0, 1000, (4, 10)).to(device)
trg = torch.randint(0, 1000, (4, 8)).to(device)
out = model(src, trg)
print("✅ Seq2Seq output shape:", out.shape)  # Expected: [4, 8, 1000]
EOF
```

**Test Image Captioning:**

```bash
python3 - <<'EOF'
import torch
from caption_model import ImageCaptioningModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = ImageCaptioningModel(embed_size=512, hidden_size=512, vocab_size=5000, num_layers=1).to(device)
model.eval()

images   = torch.randn(2, 3, 224, 224).to(device)
captions = torch.randint(0, 5000, (2, 15)).to(device)
out = model(images, captions)
print("✅ Caption output shape:", out.shape)  # Expected: [2, 15, 5000]
EOF
```

### 5. Open the frontend dashboard

No server needed — just open the HTML file directly in your browser:

```bash
# macOS
open index.html

# Linux
xdg-open index.html

# Windows
start index.html
```

Or manually drag `index.html` into any Chrome / Firefox / Edge tab.

### 6. Push to GitHub

```bash
git init
git add seq2seq_model.py caption_model.py index.html README.md
git commit -m "feat: seq2seq and image captioning with attention — ATML Lab 7"
git remote add origin https://github.com/YOUR_USERNAME/atml-lab7.git
git branch -M main
git push -u origin main
```

After taking screenshots of the running app, add them too:

```bash
mkdir screenshots
# copy your .png files into screenshots/
git add screenshots/
git commit -m "docs: add application screenshots"
git push
```

---

## 🧠 Model 1 — Seq2Seq with Bahdanau Attention

**File:** `seq2seq_model.py`

### Architecture overview

```
[Source tokens]
      ↓
  Embedding (input_size → emb_dim)
      ↓
  LSTM Encoder (emb_dim → hid_dim, n_layers)
      ↓ encoder_outputs [batch, src_len, hid_dim]
      ↓ hidden, cell [n_layers, batch, hid_dim]
      ↓
  ┌─────────────────────────────────────────────────────┐
  │  Decoder step t:                                    │
  │  input [batch] → Embedding → embedded [batch,1,emb] │
  │  Attention(hidden[-1], encoder_outputs)             │
  │    → energy = tanh(W[hidden; enc_out])              │
  │    → alpha  = softmax(v · energy)  [batch,src_len]  │
  │    → context = bmm(alpha, enc_out) [batch,1,hid]    │
  │  LSTM([embedded; context]) → output [batch,1,hid]   │
  │  FC([output; context; embedded]) → logits [batch,V] │
  └─────────────────────────────────────────────────────┘
      ↓
  [Target tokens] — teacher forcing with ratio p
```

### Components

| Class | Description |
|---|---|
| `Encoder` | Multi-layer LSTM that encodes source tokens into hidden states |
| `Attention` | Bahdanau-style additive attention — computes alignment scores over all encoder outputs |
| `Decoder` | Single-step LSTM decoder that attends to encoder outputs and predicts the next token |
| `Seq2Seq` | Wraps encoder and decoder; handles teacher forcing loop over target sequence |

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `input_size` | vocab-dependent | Source vocabulary size |
| `output_size` | vocab-dependent | Target vocabulary size |
| `emb_dim` | **256** | Embedding dimension for both encoder and decoder |
| `hid_dim` | **512** | LSTM hidden state dimension (must match enc ↔ dec) |
| `n_layers` | **2** | Number of LSTM layers (must match enc ↔ dec) |
| `dropout` | **0.5** | Dropout applied to embeddings and between LSTM layers |
| `teacher_forcing_ratio` | **0.5** | Probability of using ground-truth token as next input during training |

### Tensor shapes — one decoder step

```python
embedded    : [batch, 1, emb_dim]                     # from Embedding
hidden_rep  : [batch, src_len, hid_dim]                # decoder hidden repeated
energy      : [batch, src_len, hid_dim]                # after tanh(W[h;enc])
alpha (attn): [batch, src_len]                         # softmax attention weights
context     : [batch, 1, hid_dim]                      # weighted sum of enc outputs
rnn_input   : [batch, 1, emb_dim + hid_dim]            # cat(embedded, context)
rnn_output  : [batch, 1, hid_dim]
fc_input    : [batch, hid_dim * 2 + emb_dim]           # cat(output, context, embedded)
prediction  : [batch, output_size]                     # final logits
```

### Attention mechanism (Bahdanau)

The `Attention` module computes a context vector at each decoder step:

```python
# hidden: [batch, hid_dim]   (decoder's top layer hidden state)
# encoder_outputs: [batch, src_len, hid_dim]

hidden_expanded = hidden.unsqueeze(1).repeat(1, src_len, 1)  # [batch, src_len, hid_dim]
energy = tanh(Linear(hid_dim*2, hid_dim)(cat([hidden_expanded, encoder_outputs], dim=2)))
attention_weights = softmax(Linear(hid_dim, 1)(energy).squeeze(2), dim=1)
```

---

## 🖼️ Model 2 — Image Captioning with Spatial Attention

**File:** `caption_model.py`

### Architecture overview

```
[Image: batch, 3, H, W]
      ↓
  ResNet-50 (pretrained, last 2 layers removed)
      ↓ features [batch, 2048, h, w]   (h=w=7 for 224×224 input)
      ↓ reshape  [batch, h*w, 2048]
      ↓ Linear(2048 → embed_size)
      ↓ features [batch, num_pixels, embed_size]
      ↓
  init_h = Linear(embed_size, hidden_size)(mean_features)  → [num_layers, batch, hidden]
  init_c = Linear(embed_size, hidden_size)(mean_features)  → [num_layers, batch, hidden]
      ↓
  ┌──────────────────────────────────────────────────────────┐
  │  For each caption step t:                                │
  │  CaptionAttention(features, h[-1]):                      │
  │    hidden_rep = h[-1].unsqueeze(1).repeat(1,npix,1)      │
  │    energy = tanh(Linear(embed+hid, hid)(cat[feat,hrep])) │
  │    alpha = softmax(Linear(hid,1)(energy).squeeze(2))     │
  │    context = (features * alpha.unsqueeze(2)).sum(dim=1)  │
  │  LSTM([embed_token; context]) → out [batch, 1, hidden]   │
  │  Linear(hidden, vocab_size) → logits [batch, vocab_size] │
  └──────────────────────────────────────────────────────────┘
      ↓
  [Caption tokens]
```

### Components

| Class | Description |
|---|---|
| `ImageEncoder` | ResNet-50 (pretrained) with avg-pool and FC removed; projects spatial features via `Linear(2048, embed_size)` |
| `CaptionAttention` | Soft attention over pixel-level features; returns context vector and attention weights α |
| `CaptionDecoder` | LSTM decoder; initialises hidden/cell from mean image features; attends each step |
| `ImageCaptioningModel` | End-to-end model; includes `caption_image()` for single-image greedy inference |

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `embed_size` | **512** | Projection size from ResNet features; also the decoder word embedding size |
| `hidden_size` | **512** | LSTM hidden dimension |
| `vocab_size` | dataset-dependent | Target vocabulary size |
| `num_layers` | **1** | Number of LSTM layers in the decoder |
| `dropout` (encoder) | **0.5** | Applied to projected CNN features |

### Tensor shapes — captioning pipeline

```python
# Encoder
resnet_out   : [batch, 2048, 7, 7]          # for 224×224 input
features_flat: [batch, 49, 2048]             # spatial grid flattened
features_proj: [batch, 49, embed_size]       # after Linear + Dropout

# Attention (per step)
hidden_rep   : [batch, 49, hidden_size]      # top LSTM hidden repeated
energy       : [batch, 49, hidden_size]      # after tanh + Linear
alpha        : [batch, 49]                   # softmax — attention over 49 pixels
context      : [batch, embed_size]           # weighted pixel sum

# Decoder (per step)
embedded_tok : [batch, 1, embed_size]
lstm_input   : [batch, 1, embed_size * 2]   # cat(embedded, context)
lstm_out     : [batch, 1, hidden_size]
logits       : [batch, vocab_size]
```

### Greedy inference — `caption_image()`

```python
model.caption_image(image, tokenizer, max_length=20)
# 1. Encode image → spatial features
# 2. Init hidden/cell from mean features
# 3. Start with <sos> token
# 4. At each step: attend, embed, LSTM, argmax
# 5. Stop at <eos> or max_length
# Returns: list of decoded token strings
```

---

## ⚡ Quick start

### Install dependencies

```bash
pip install torch torchvision
```

### Usage — Seq2Seq

```python
from seq2seq_model import Encoder, Decoder, Seq2Seq
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

INPUT_DIM  = 5000   # source vocab size
OUTPUT_DIM = 5000   # target vocab size
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
HID_DIM    = 512
N_LAYERS   = 2
ENC_DROPOUT = 0.5
DEC_DROPOUT = 0.5

enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, ENC_DROPOUT).to(device)
dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DEC_DROPOUT).to(device)
model = Seq2Seq(enc, dec, device).to(device)

src = torch.randint(0, INPUT_DIM, (32, 15)).to(device)   # [batch=32, src_len=15]
trg = torch.randint(0, OUTPUT_DIM, (32, 12)).to(device)  # [batch=32, trg_len=12]

output = model(src, trg, teacher_forcing_ratio=0.5)
# output: [32, 12, 5000]
```

### Usage — Image Captioning

```python
from caption_model import ImageCaptioningModel
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = ImageCaptioningModel(
    embed_size=512,
    hidden_size=512,
    vocab_size=10000,
    num_layers=1
).to(device)

images   = torch.randn(8, 3, 224, 224).to(device)   # [batch=8, C, H, W]
captions = torch.randint(0, 10000, (8, 20)).to(device)  # [batch=8, seq_len=20]

outputs = model(images, captions)
# outputs: [8, 20, 10000]
```

---

## 🖥️ Frontend dashboard

Open `index.html` in any modern browser. No server required.

**Tabs:**

| Tab | Description |
|---|---|
| **Overview** | Architecture diagrams and full parameter summary |
| **Seq2Seq** | Configure and simulate a Seq2Seq forward pass; inspect tensor shapes |
| **Image Captioning** | Upload an image; simulate caption generation with attention weights |
| **Attention Viz** | Enter custom tokens and render an interactive attention heatmap |
| **Training** | Simulate training epochs and plot loss curves for either model |

### Screenshots

> _Add screenshots of your application here after running it in the browser._

```
screenshots/
├── overview.png
├── seq2seq_demo.png
├── caption_demo.png
├── attention_heatmap.png
└── training_loss.png
```

---

## 📐 Key design decisions

### Why Bahdanau (additive) attention?

Bahdanau attention uses a small feedforward network to compute alignment scores — `score(h_dec, h_enc) = v · tanh(W1·h_dec + W2·h_enc)`. This lets the decoder dynamically focus on different parts of the input at each step, significantly outperforming fixed-context (vanilla) seq2seq especially on long sequences.

### Why remove the last two ResNet-50 layers?

`AdaptiveAvgPool2d` and the final `Linear` collapse the spatial information into a single vector. By removing them we preserve the 7×7 spatial grid of feature maps, giving the attention module 49 distinct "visual regions" to attend over instead of a single global representation.

### Teacher forcing

During training, with probability `teacher_forcing_ratio` the ground-truth previous token is fed as the next decoder input (rather than the model's own prediction). This speeds up convergence but can cause exposure bias — the model never sees its own errors during training. Setting the ratio to 0.5 strikes a balance.

---

## 📚 References

- Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015.
- Xu, K., et al. (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. ICML 2015.
- He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
