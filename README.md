# 🚀 ATML Lab 7 — Seq2Seq + Image Captioning with Attention

Interactive web application demonstrating **Encoder-Decoder architectures with Attention**, including:

* 🧠 Seq2Seq (text → text)
* 🖼️ Image Captioning (image → text using BLIP + ResNet)
* 🎯 Attention Visualization (token-level + spatial)

---

## 📁 Project Structure

```
.
├── app.py                # Flask backend (API + model execution)
├── seq2seq_model.py     # Seq2Seq model (Encoder, Decoder, Attention)
├── caption_model.py     # Image captioning model (ResNet + LSTM + Attention)
├── index.html           # Frontend dashboard
└── README.md
```

---

## ⚙️ Architecture (Quick Overview)

### 🔹 Seq2Seq Model

```
Input Tokens → Embedding → LSTM Encoder
                ↓
            Attention
                ↓
         LSTM Decoder → Output Tokens
```

* Bahdanau Attention
* Teacher forcing supported
* Configurable parameters (embedding, hidden size, layers)

---

### 🔹 Image Captioning Model

```
Image → ResNet-50 → Feature Map
                      ↓
                 Attention
                      ↓
                  LSTM → Caption
```

* CNN Encoder: ResNet-50 (pretrained)
* Decoder: LSTM + spatial attention
* Uses BLIP for real caption generation

---

### 🔹 System Flow

```
Frontend (index.html)
        ↓
Flask Backend (app.py)
        ↓
Model Execution (PyTorch)
        ↓
JSON Response → UI Visualization
```

---

## ▶️ How to Run (Step-by-Step)

### 1️⃣ Install dependencies

⚠️ IMPORTANT: Use correct package names

```bash
pip install flask torch torchvision pillow transformers
```

---

### 2️⃣ Run backend server

```bash
python app.py
```

Expected output:

```
Running on http://127.0.0.1:5000
```

---

### 3️⃣ Open the application

Open in browser:

```
http://localhost:5000
```

---

### ⚠️ First Run Notes

* ResNet-50 will download (~100MB)
* BLIP model will download (~900MB)
* This happens **only once**

---

## 🧪 Sample Run (Actual Output)

```
GET / → 200
POST /api/seq2seq → 200
POST /api/caption → 200
POST /api/attention → 200
```

✔ Backend running successfully
✔ APIs responding correctly
✔ Models loaded and executed

---

## Application

> Add your screenshots in `/screenshots` folder

### 🔹 Overview

> <img width="1900" height="866" alt="image" src="https://github.com/user-attachments/assets/3ba4a2ea-8edc-46af-83ac-ddc76cfe9cfa" />

> <img width="1902" height="872" alt="image" src="https://github.com/user-attachments/assets/23f5bc03-711f-493d-be98-a0918ad2895c" />

### 🔹 Seq2Seq Output

> <img width="1896" height="870" alt="image" src="https://github.com/user-attachments/assets/56919f59-220a-4078-bf80-76a7b9a73820" />


### 🔹 Image Captioning

> <img width="1897" height="872" alt="image" src="https://github.com/user-attachments/assets/cf1c51f0-7e31-4fb8-b9f2-b3686b9794e5" />

> <img width="1899" height="874" alt="image" src="https://github.com/user-attachments/assets/128eb168-1b6a-41a9-b6a7-ab4379d630c4" />

### 🔹 Attention Visualization

> <img width="1919" height="870" alt="image" src="https://github.com/user-attachments/assets/76e14627-66ad-4a2b-9eaa-f9114ead1dae" />

### 🔹 Training Simulator

<img width="1901" height="868" alt="image" src="https://github.com/user-attachments/assets/d3a31ce4-2a3b-4bc3-a9c7-a351351bed78" />

---

## 🧠 Key Features

* 🔁 Real-time model execution (no training required)
* 📊 Tensor shape visualization
* 🎯 Attention heatmaps (text + image)
* 🖼️ Real image captioning using BLIP
* ⚙️ Adjustable model parameters (UI controls)
  
---

## 👨‍💻 Author

Dhruv Marwal
> [GitHub](https://github.com/DhruvMarwal/Image-Captioning.git),
> [LinkedIn](www.linkedin.com/in/dhruvmarwal)

