"""
app.py — Flask backend for ATML Lab 7: Encoder-Decoder with Attention
Wires up the real seq2seq_model.py and caption_model.py to the frontend.

Run:
    pip install flask torch torchvision pillow
    python app.py

The frontend (index.html) should be in the same directory.
API base: http://localhost:5000
"""

import io
import base64
import traceback

import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify, send_from_directory

# ── local model files ──────────────────────────────────────────────────────────
from seq2seq_model import Encoder, Decoder, Seq2Seq
from caption_model import ImageEncoder, CaptionDecoder, ImageCaptioningModel

app = Flask(__name__, static_folder=".", static_url_path="")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ══════════════════════════════════════════════════════════════════════════════
# Serve the frontend
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  /api/seq2seq  — forward pass through Seq2Seq model
# ══════════════════════════════════════════════════════════════════════════════
# Expected JSON body:
#   { src_tokens: ["the","cat","sat"],
#     trg_len: 8, tf_ratio: 0.5,
#     emb_dim: 256, hid_dim: 512, n_layers: 2, dropout: 0.5 }
#
# Returns:
#   { enc_out_shape, hidden_shape, cell_shape, src_len,
#     outputs_shape, step_log: [...], shape_trace, predicted_tokens: [...] }
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/seq2seq", methods=["POST"])
def api_seq2seq():
    try:
        data = request.get_json(force=True)

        src_tokens: list[str] = data.get("src_tokens", ["the", "cat", "sat"])
        trg_len:    int       = int(data.get("trg_len",   8))
        tf_ratio:   float     = float(data.get("tf_ratio",  0.5))
        emb_dim:    int       = int(data.get("emb_dim",   128))
        hid_dim:    int       = int(data.get("hid_dim",   256))
        n_layers:   int       = int(data.get("n_layers",  2))
        dropout:    float     = float(data.get("dropout",   0.3))

        src_len   = len(src_tokens)
        vocab_size = max(1000, src_len + 50)   # tiny toy vocab
        batch_size = 1

        # ── Build a fresh toy model (no pre-trained weights needed) ──────────
        encoder = Encoder(vocab_size, emb_dim, hid_dim, n_layers, dropout).to(DEVICE)
        decoder = Decoder(vocab_size, emb_dim, hid_dim, n_layers, dropout).to(DEVICE)
        model   = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)
        model.eval()

        # ── Dummy token indices ──────────────────────────────────────────────
        src = torch.randint(0, vocab_size, (batch_size, src_len)).to(DEVICE)
        trg = torch.randint(0, vocab_size, (batch_size, trg_len)).to(DEVICE)

        # ── Encoder pass ─────────────────────────────────────────────────────
        with torch.no_grad():
            enc_outputs, hidden, cell = encoder(src)

        enc_out_shape = list(enc_outputs.shape)   # [B, src_len, hid_dim]
        hidden_shape  = list(hidden.shape)          # [n_layers, B, hid_dim]
        cell_shape    = list(cell.shape)

        # ── Full Seq2Seq forward (with teacher forcing) ───────────────────────
        with torch.no_grad():
            outputs = model(src, trg, teacher_forcing_ratio=tf_ratio)
        # outputs: [B, trg_len, vocab_size]

        outputs_shape = list(outputs.shape)

        # ── Per-step log ─────────────────────────────────────────────────────
        step_log = []
        with torch.no_grad():
            enc_out2, h, c = encoder(src)
            inp = trg[:, 0]
            import random as _random
            for t in range(1, trg_len):
                pred, h, c = decoder(inp, h, c, enc_out2)
                top1       = pred.argmax(1).item()
                tf_used    = _random.random() < tf_ratio
                step_log.append({
                    "step":          t,
                    "teacher_force": bool(tf_used),
                    "top1_idx":      top1,
                    "top1_prob":     float(F.softmax(pred, dim=-1).max().item()),
                })
                inp = trg[:, t] if tf_used else pred.argmax(1)

        # ── Shape trace (one decoder step) ───────────────────────────────────
        shape_trace = (
            f"embedded:    [{batch_size}, 1, {emb_dim}]\n"
            f"attention:   [{batch_size}, 1, {src_len}]  ← softmax over src_len\n"
            f"context:     [{batch_size}, 1, {hid_dim}]  ← bmm(attn, enc_out)\n"
            f"rnn_input:   [{batch_size}, 1, {emb_dim + hid_dim}]\n"
            f"rnn_output:  [{batch_size}, 1, {hid_dim}]\n"
            f"fc_input:    [{batch_size}, {hid_dim * 2 + emb_dim}]  = hid + ctx + emb\n"
            f"prediction:  [{batch_size}, {vocab_size}]"
        )

        # ── Predicted token sequence (greedy, no teacher forcing) ─────────────
        predicted_tokens = []
        special = {"<sos>": 0, "<eos>": 1}
        idx_to_tok = {v: k for k, v in special.items()}
        with torch.no_grad():
            enc_out3, h3, c3 = encoder(src)
            inp3 = trg[:, 0]
            for t in range(1, trg_len):
                pred3, h3, c3 = decoder(inp3, h3, c3, enc_out3)
                top1 = pred3.argmax(1).item()
                tok  = idx_to_tok.get(top1, f"tok_{top1}")
                predicted_tokens.append(tok)
                inp3 = pred3.argmax(1)

        return jsonify({
            "enc_out_shape":    enc_out_shape,
            "hidden_shape":     hidden_shape,
            "cell_shape":       cell_shape,
            "src_len":          src_len,
            "emb_dim":          emb_dim,
            "hid_dim":          hid_dim,
            "n_layers":         n_layers,
            "outputs_shape":    outputs_shape,
            "vocab_size":       vocab_size,
            "step_log":         step_log,
            "shape_trace":      shape_trace,
            "predicted_tokens": predicted_tokens,
        })

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


# ══════════════════════════════════════════════════════════════════════════════
# 2.  /api/caption  — image captioning forward pass
# ══════════════════════════════════════════════════════════════════════════════
# Uses BLIP (Salesforce) for the real caption text, and caption_model.py for
# the ResNet-50 feature map, attention weights, and tensor shape demo.
#
# First run downloads ~900 MB of BLIP weights to ~/.cache/huggingface/
# ══════════════════════════════════════════════════════════════════════════════

# ── Lazy-load BLIP once at first request ─────────────────────────────────────
_blip_processor = None
_blip_model     = None

def _load_blip():
    global _blip_processor, _blip_model
    if _blip_model is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        print("Loading BLIP model (first run — downloads ~900 MB)…")
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model     = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(DEVICE)
        _blip_model.eval()
        print("BLIP loaded.")
    return _blip_processor, _blip_model


@app.route("/api/caption", methods=["POST"])
def api_caption():
    try:
        from PIL import Image
        import torchvision.transforms as T

        data     = request.get_json(force=True)
        img_b64  = data.get("image_b64", "")
        max_len  = int(data.get("max_len",  20))
        emb_size = int(data.get("emb_size", 512))
        hid_size = int(data.get("hid_size", 512))

        # ── Decode image ─────────────────────────────────────────────────────
        if not img_b64:
            pil_img      = Image.new("RGB", (224, 224), color=(128, 128, 128))
            image_tensor = torch.randn(1, 3, 224, 224).to(DEVICE)
        else:
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            img_bytes    = base64.b64decode(img_b64)
            pil_img      = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            tfm          = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std= [0.229, 0.224, 0.225]),
            ])
            image_tensor = tfm(pil_img).unsqueeze(0).to(DEVICE)

        # ══ Part 1: BLIP — real caption ══════════════════════════════════════
        processor, blip = _load_blip()
        blip_inputs = processor(pil_img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            blip_ids = blip.generate(
                **blip_inputs,
                max_new_tokens=max_len,
                num_beams=4,
                early_stopping=True,
            )
        blip_caption = processor.decode(blip_ids[0], skip_special_tokens=True)

        # Split BLIP caption into tokens for the chip display
        blip_words        = blip_caption.strip().split()
        caption_tokens    = ["<sos>"] + blip_words + ["<eos>"]

        # ══ Part 2: caption_model.py — ResNet features + attention weights ═══
        enc_model = ImageEncoder(emb_size).to(DEVICE)
        for p in enc_model.resnet.parameters():
            p.requires_grad_(False)
        enc_model.eval()

        dec_model = CaptionDecoder(emb_size, hid_size, vocab_size=1000, num_layers=1).to(DEVICE)
        dec_model.eval()

        with torch.no_grad():
            features = enc_model(image_tensor)   # [1, num_pixels, emb_size]

        num_pixels = features.shape[1]
        H = W = int(num_pixels ** 0.5)

        feat_out = (
            f"ResNet-50 conv features:  [1, 2048, {H}, {W}]\n"
            f"Flattened + permuted:     [1, {num_pixels}, 2048]\n"
            f"After Linear(2048→{emb_size}):  [1, {num_pixels}, {emb_size}]\n\n"
            f"num_pixels = {H}×{W} = {num_pixels}\n"
            f"init_h, init_c from mean pooling → Linear({emb_size}, {hid_size})\n\n"
            f"BLIP caption: \"{blip_caption}\""
        )

        # Run attention over BLIP word count so the attn_log aligns with tokens
        attn_log = []
        with torch.no_grad():
            h, c = dec_model.init_hidden(features)
            inp  = torch.zeros(1, 1, dtype=torch.long).to(DEVICE)

            for step, word in enumerate(blip_words):
                context, alpha = dec_model.attention(features, h[-1])
                embedded       = dec_model.embed(inp)
                lstm_input     = torch.cat((embedded, context.unsqueeze(1)), dim=2)
                _, (h, c)      = dec_model.lstm(lstm_input, (h, c))

                alpha_np  = alpha.squeeze(0).cpu().tolist()
                top5_idx  = sorted(range(len(alpha_np)), key=lambda i: alpha_np[i], reverse=True)[:5]
                top5_vals = [round(alpha_np[i], 4) for i in top5_idx]
                attn_log.append({
                    "step":       step,
                    "token":      word,
                    "top5_pix":   top5_idx,
                    "top5_alpha": top5_vals,
                    "full_alpha": [round(v, 4) for v in alpha_np],
                })
                inp = torch.zeros_like(inp)  # advance step

        return jsonify({
            "feat_out":       feat_out,
            "caption_tokens": caption_tokens,
            "caption_text":   blip_caption,
            "attn_log":       attn_log,
            "num_pixels":     num_pixels,
            "grid_h":         H,
            "grid_w":         W,
        })

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


# ══════════════════════════════════════════════════════════════════════════════
# 3.  /api/attention  — attention heatmap weights
# ══════════════════════════════════════════════════════════════════════════════
# Expected JSON body:
#   { src: ["I","love","cats"], trg: ["Je","aime","les","chats"],
#     hid_dim: 256 }
#
# Returns:
#   { weights: [[...], ...] }   row = trg token, col = src token
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/attention", methods=["POST"])
def api_attention():
    try:
        from seq2seq_model import Attention

        data    = request.get_json(force=True)
        src     = data.get("src", ["I", "love", "cats"])
        trg     = data.get("trg", ["Je", "aime", "les", "chats"])
        hid_dim = int(data.get("hid_dim", 256))

        src_len = len(src)
        trg_len = len(trg)

        attn_module = Attention(hid_dim).to(DEVICE)
        attn_module.eval()

        weights = []
        with torch.no_grad():
            # Simulate encoder outputs for each src token
            enc_out = torch.randn(1, src_len, hid_dim).to(DEVICE)
            for _ in range(trg_len):
                hidden = torch.randn(1, hid_dim).to(DEVICE)
                a      = attn_module(hidden, enc_out)   # [1, src_len]
                weights.append(a.squeeze(0).cpu().tolist())

        return jsonify({"weights": weights})

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


# ══════════════════════════════════════════════════════════════════════════════
# 4.  /api/train  — simulate training loss curves
# ══════════════════════════════════════════════════════════════════════════════
# Expected JSON body:
#   { model: "seq2seq"|"caption", epochs: 10, lr: 0.001,
#     batch: 32, optim: "adam" }
#
# Returns:
#   { train_losses: [...], val_losses: [...] }
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/train", methods=["POST"])
def api_train():
    """
    We can't run real training in a single HTTP request, but we can simulate
    a realistic loss curve by running a few gradient steps on a tiny random
    batch so the numbers are generated by actual PyTorch autograd, not Math.random().
    """
    try:
        import math

        data   = request.get_json(force=True)
        model_type = data.get("model", "seq2seq")
        epochs     = min(int(data.get("epochs", 10)), 30)   # cap for speed
        lr         = float(data.get("lr",     0.001))
        batch_size = int(data.get("batch",    32))
        optim_name = data.get("optim", "adam").lower()

        # ── Build toy model + optimizer ───────────────────────────────────────
        vocab_size  = 500
        emb_dim     = 64
        hid_dim     = 128
        n_layers    = 1
        dropout     = 0.0          # no dropout for tiny toy training

        if model_type == "seq2seq":
            encoder = Encoder(vocab_size, emb_dim, hid_dim, n_layers, dropout).to(DEVICE)
            decoder = Decoder(vocab_size, emb_dim, hid_dim, n_layers, dropout).to(DEVICE)
            model   = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)
        else:
            emb_size = 64
            hid_size = 128
            enc_m = ImageEncoder(emb_size).to(DEVICE)
            # freeze heavy ResNet layers — only train projection + decoder
            for p in enc_m.resnet.parameters():
                p.requires_grad_(False)
            dec_m = CaptionDecoder(emb_size, hid_size, vocab_size, num_layers=1).to(DEVICE)
            model = torch.nn.ModuleList([enc_m, dec_m])

        params = [p for p in (model.parameters() if hasattr(model, "parameters")
                               else list(model[0].parameters()) + list(model[1].parameters()))
                  if p.requires_grad]

        if optim_name == "sgd":
            optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        elif optim_name == "rmsprop":
            optimizer = torch.optim.RMSprop(params, lr=lr)
        else:
            optimizer = torch.optim.Adam(params, lr=lr)

        criterion = torch.nn.CrossEntropyLoss(ignore_index=0)

        train_losses = []
        val_losses   = []

        for epoch in range(epochs):
            # ── One mini-train step ──────────────────────────────────────────
            model.train() if hasattr(model, "train") else [m.train() for m in model]

            if model_type == "seq2seq":
                src = torch.randint(1, vocab_size, (batch_size, 8)).to(DEVICE)
                trg = torch.randint(1, vocab_size, (batch_size, 6)).to(DEVICE)
                optimizer.zero_grad()
                out  = model(src, trg, teacher_forcing_ratio=0.5)  # [B, trg_len, V]
                loss = criterion(out[:, 1:].reshape(-1, vocab_size),
                                 trg[:, 1:].reshape(-1))
            else:
                # Caption model: fake image features instead of real ResNet
                enc_m, dec_m = model[0], model[1]
                fake_imgs = torch.randn(batch_size, 3, 224, 224).to(DEVICE)
                captions  = torch.randint(1, vocab_size, (batch_size, 8)).to(DEVICE)
                optimizer.zero_grad()
                with torch.no_grad():
                    feats = enc_m(fake_imgs)
                out  = dec_m(feats, captions)
                loss = criterion(out[:, 1:].reshape(-1, vocab_size),
                                 captions[:, 1:].reshape(-1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            train_loss = round(loss.item(), 4)

            # ── Val: forward only, no grad ────────────────────────────────────
            with torch.no_grad():
                if model_type == "seq2seq":
                    val_src = torch.randint(1, vocab_size, (batch_size, 8)).to(DEVICE)
                    val_trg = torch.randint(1, vocab_size, (batch_size, 6)).to(DEVICE)
                    val_out  = model(val_src, val_trg, teacher_forcing_ratio=0.0)
                    val_loss = criterion(val_out[:, 1:].reshape(-1, vocab_size),
                                         val_trg[:, 1:].reshape(-1)).item()
                else:
                    fake_imgs2 = torch.randn(batch_size, 3, 224, 224).to(DEVICE)
                    captions2  = torch.randint(1, vocab_size, (batch_size, 8)).to(DEVICE)
                    feats2 = enc_m(fake_imgs2)
                    val_out  = dec_m(feats2, captions2)
                    val_loss = criterion(val_out[:, 1:].reshape(-1, vocab_size),
                                         captions2[:, 1:].reshape(-1)).item()

            train_losses.append(train_loss)
            val_losses.append(round(val_loss, 4))

        return jsonify({
            "train_losses": train_losses,
            "val_losses":   val_losses,
            "epochs":       epochs,
            "lr":           lr,
            "batch":        batch_size,
            "optim":        optim_name,
            "model":        model_type,
        })

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Running on device: {DEVICE}")
    print("Open http://localhost:5000 in your browser.")
    app.run(debug=True, port=5000)