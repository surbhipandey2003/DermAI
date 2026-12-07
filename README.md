# 🩺 DermAI — Multimodal Skin Lesion Analysis

DermAI is a Flask web application that analyses a skin lesion by combining three models: a *ResNet18 CNN* for the image, an *LSTM* for a symptom questionnaire, and a *retrieval (RAG) engine* for disease information. The three signals are fused into a single prediction with a confidence score, urgency level, specialist referral, and reference links.

## 🚀 Live Demo

Try it live: [https://surbhipandey2003-dermai.hf.space](https://surbhipandey2003-dermai.hf.space)

> ⏳ If the app is sleeping, open the link and wait about 1 minute for it to restart.

## ✨ Features

- Image-based classification (ResNet18 CNN)
- Symptom questionnaire scoring (LSTM, with rule-based fallback)
- Late fusion of image + questionnaire (with weighted-average fallback)
- Retrieval engine for disease overviews, ICD-10 codes, and red flags
- REST API + simple web interface

## 🧠 How it works

1. The user uploads a lesion image and optionally answers a short symptom questionnaire.
2. The CNN produces an image-based probability; the LSTM scores the questionnaire.
3. A fusion step combines both into a final prediction and confidence.
4. The retrieval engine attaches disease info, urgency, and a specialist referral.

## 🛠️ Tech stack

Python · Flask · PyTorch · torchvision · Pillow · scikit-learn · Docker

## 💻 Run locally

```bash
git clone https://github.com/surbhipandey2003/DermAI.git
cd DermAI
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:5000`

## 🐳 Run with Docker

```bash
docker build -t dermai .
docker run -p 7860:7860 dermai
```

Then open `http://localhost:7860`

## 📦 Note on model files

The trained image model (`skin_cancer_resnet18.pth`, ~43 MB) is not stored in this repository because of GitHub's 25 MB browser upload limit. The full version with the model is available in the [Hugging Face Space files](https://huggingface.co/spaces/surbhipandey2003/DermAI/tree/main). Download the file from there and place it in the project folder to run locally.

## ⚠️ Disclaimer

DermAI is a student / research project for educational and demonstration purposes only. It is *not a medical device* and must *not* be used for diagnosis, treatment, or any clinical decision. Always consult a qualified healthcare professional.
