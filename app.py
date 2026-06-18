from __future__ import annotations

import io
import os
import sys
import traceback
from datetime import datetime

from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from PIL import Image

SRC_DIR = os.path.join(os.path.dirname(__file__), "Src")
sys.path.insert(0, SRC_DIR)

from Src.fusion_model import get_predictor, CLASS_KEYS
from Src.rag_engine import KNOWLEDGE_BASE, retrieve
from Src.symptom_lstm import CLASS_NAMES

app = Flask(__name__)
CORS(app)

BASE_DIR    = os.path.dirname(__file__)
CNN_PATH    = os.path.join(BASE_DIR, "skin_cancer_resnet18.pth")
LSTM_PATH   = os.path.join(BASE_DIR, "symptom_lstm.pth")
FUSION_PATH = os.path.join(BASE_DIR, "fusion_mlp.pth")

_predictor = None

def get_model():
    global _predictor
    if _predictor is None:
        _predictor = get_predictor(
            cnn_path=CNN_PATH,
            lstm_path=LSTM_PATH,
            fusion_path=FUSION_PATH,
        )
    return _predictor

QUESTIONNAIRE = [
    {"id": "pain",           "question": "Rate pain at the lesion (0=none, 5=severe)",         "type": "scale",   "min": 0, "max": 5},
    {"id": "itching",        "question": "Is the lesion itchy?",                               "type": "boolean"},
    {"id": "bleeding",       "question": "Has it bled spontaneously (no trauma)?",             "type": "boolean"},
    {"id": "duration_weeks", "question": "How many weeks has it been present?",                "type": "number",  "min": 0, "max": 520},
    {"id": "growth_speed",   "question": "Growth speed (0=static … 3=rapidly growing)",        "type": "scale",   "min": 0, "max": 3},
    {"id": "family_history", "question": "Family history of skin cancer?",                     "type": "boolean"},
    {"id": "color_change",   "question": "Has it changed colour or show multiple colours?",    "type": "boolean"},
]

def _parse_image():
    if "image" in request.files:
        return Image.open(request.files["image"].stream).convert("RGB")
    if request.data and request.content_type and "image" in request.content_type:
        return Image.open(io.BytesIO(request.data)).convert("RGB")
    return None

def _parse_answers():
    if request.is_json:
        data = request.get_json(force=True) or {}
        return data.get("answers", data)
    answers = {}
    for q in QUESTIONNAIRE:
        val = request.form.get(q["id"])
        if val is not None:
            try:
                answers[q["id"]] = int(val)
            except ValueError:
                answers[q["id"]] = 0
    return answers

def _error(msg, code=400):
    return jsonify({"success": False, "error": msg}), code

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "models": {
            "cnn":        "loaded" if os.path.isfile(CNN_PATH)    else "missing",
            "lstm":       "loaded" if os.path.isfile(LSTM_PATH)   else "rule-based fallback",
            "fusion_mlp": "loaded" if os.path.isfile(FUSION_PATH) else "weighted-average fallback",
        },
    })

@app.route("/api/diseases")
def diseases():
    result = [
        {"key": k, "full_name": e["full_name"], "icd10": e["icd10"],
         "urgency": e["urgency"],
         "wikipedia_url": f"https://en.wikipedia.org/wiki/{e['wikipedia_slug']}"}
        for k, e in KNOWLEDGE_BASE.items()
    ]
    return jsonify({"success": True, "diseases": result})

@app.route("/api/questions")
def questions():
    return jsonify({"success": True, "total": len(QUESTIONNAIRE), "questions": QUESTIONNAIRE})

@app.route("/api/predict", methods=["POST"])
def predict_image():
    try:
        image = _parse_image()
        if image is None:
            return _error("No image provided. Send as multipart/form-data field 'image'.")
        result = get_model().predict(image=image, answers={})
        result["success"] = True
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return _error(str(exc), 500)

@app.route("/api/predict/full", methods=["POST"])
def predict_full():
    try:
        image   = _parse_image()
        answers = _parse_answers()
        if image is None and not answers:
            return _error("Provide at least an image or questionnaire answers.")
        result = get_model().predict(image=image, answers=answers)
        result["success"] = True
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return _error(str(exc), 500)

@app.route("/api/questionnaire", methods=["POST"])
def questionnaire_only():
    try:
        answers = _parse_answers()
        if not answers:
            return _error("No answers provided.")
        result = get_model().predict(image=None, answers=answers)
        result["success"] = True
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return _error(str(exc), 500)

@app.route("/api/search")
def search():
    query = request.args.get("q", "").strip()
    if not query:
        return _error("Provide ?q=<query>")
    top_k = min(int(request.args.get("k", 2)), 5)
    results = retrieve(query, top_k=top_k)
    output = [
        {"key": k, "full_name": e["full_name"], "relevance": round(s, 4),
         "overview": e["overview"], "red_flags": e["red_flags"],
         "urgency": e["urgency"],
         "wikipedia_url": f"https://en.wikipedia.org/wiki/{e['wikipedia_slug']}"}
        for k, e, s in results
    ]
    return jsonify({"success": True, "query": query, "results": output})

@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_legacy():
    try:
        image = _parse_image()
        if image is None:
            return "No image uploaded", 400
        result = get_model().predict(image=image, answers={})
        os.makedirs(os.path.join(BASE_DIR, "static"), exist_ok=True)
        img_path = os.path.join(BASE_DIR, "static", "uploaded_image.jpg")
        image.save(img_path)
        return render_template(
            "result.html",
            prediction=result["primary_prediction"]["full_name"],
            description=result.get("overview", ""),
            confidence=f"{result['primary_prediction']['fused_confidence']*100:.1f}%",
            urgency=result.get("urgency", "unknown"),
            red_flags=result.get("red_flags", []),
            treatment=result.get("treatment_options", []),
            wikipedia_url=result["disease"].get("wikipedia_url", "#"),
            image_url="static/uploaded_image.jpg",
        )
    except Exception as exc:
        traceback.print_exc()
        return f"Prediction error: {exc}", 500

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Endpoint not found"}), 404

if __name__ == "__main__":
    print("DermAI – CNN + LSTM + RAG Multimodal Backend")
    app.run(debug=True, host="0.0.0.0", port=5000)
