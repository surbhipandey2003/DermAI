# 🩺 DermAI — Multimodal Skin Lesion Analysis

DermAI is a Flask web application that analyses a skin lesion by combining three models: a *ResNet18 CNN* for the image, an *LSTM* for a symptom questionnaire, and a *retrieval (RAG) engine* for disease information. The three signals are fused into a single prediction with a confidence score, urgency level, specialist referral, and reference links.

## 🚀 Live Demo

Try it live: **https://huggingface.co/spaces/surbhipandey2003/DermAI**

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

bash
pip install -r requirements.txt
python app.py
# open http://localhost:5000


## 📦 Note on model files

The trained image model (skin_cancer_resnet18.pth, ~43 MB) is not stored here because GitHub's browser upload limit is 25 MB. The full running version, including the model, is deployed on the [Hugging Face Space](https://huggingface.co/spaces/surbhipandey2003/DermAI).

## ⚠️ Disclaimer

DermAI is a student / research project for educational and demonstration purposes only. It is *not a medical device* and must *not* be used for diagnosis, treatment, or any clinical decision. Always consult a qualified healthcare professional.
