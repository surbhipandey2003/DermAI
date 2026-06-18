from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from symptom_lstm import (
    SymptomLSTM,
    load_lstm,
    predict_symptoms,
    CLASS_NAMES,
    NUM_CLASSES,
)
from rag_engine import (
    build_response_card,
    symptom_keywords_from_answers,
    get_disease_info,
)

CLASS_KEYS: List[str] = ["acne", "akiec", "bcc", "bkl", "dermat", "df", "eczema", "mel", "normals", "nv", "vasc"]

_IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class FusionMLP(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, cnn_probs: torch.Tensor, lstm_probs: torch.Tensor) -> torch.Tensor:
        x = torch.cat([cnn_probs, lstm_probs], dim=-1)
        return self.net(x)


class DermPredictor:
    def __init__(
        self,
        cnn_model: nn.Module,
        lstm_model: SymptomLSTM | None = None,
        fusion_mlp: FusionMLP | None = None,
        cnn_weight: float = 0.60,
        lstm_weight: float = 0.40,
        device: str = "cpu",
    ):
        self.cnn = cnn_model
        self.lstm = lstm_model
        self.fusion = fusion_mlp
        self.cnn_w = cnn_weight
        self.lstm_w = lstm_weight
        self.device = device

    @classmethod
    def from_paths(
        cls,
        cnn_path: str,
        lstm_path: str | None = None,
        fusion_path: str | None = None,
        device: str = "cpu",
    ) -> "DermPredictor":
        cnn = models.resnet18(weights=None)
        cnn.fc = nn.Linear(cnn.fc.in_features, NUM_CLASSES)
        state = torch.load(cnn_path, map_location=device)
        cnn.load_state_dict(state)
        cnn.eval()
        cnn.to(device)
        print(f"[CNN] Loaded from {cnn_path}")

        lstm = load_lstm(lstm_path, device=device)

        fusion = None
        if fusion_path and os.path.isfile(fusion_path):
            fusion = FusionMLP()
            fusion.load_state_dict(torch.load(fusion_path, map_location=device))
            fusion.eval()
            fusion.to(device)
            print(f"[Fusion] Loaded from {fusion_path}")

        return cls(cnn, lstm, fusion, device=device)

    @torch.no_grad()
    def _run_cnn(self, image: Image.Image) -> np.ndarray:
        """Returns (NUM_CLASSES,) softmax probabilities."""
        tensor = _IMG_TRANSFORM(image).unsqueeze(0).to(self.device)
        logits = self.cnn(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        return probs

    def _run_lstm(self, answers: Dict) -> np.ndarray:
        """Returns (NUM_CLASSES,) risk probabilities."""
        return predict_symptoms(
            answers,
            lstm_model=self.lstm,
            use_rule_fallback=(self.lstm is None),
        )

    def _fuse(self, cnn_probs: np.ndarray, lstm_probs: np.ndarray) -> np.ndarray:
        if self.fusion is not None:
            cnn_t = torch.tensor(cnn_probs, dtype=torch.float32).unsqueeze(0)
            lstm_t = torch.tensor(lstm_probs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits = self.fusion(cnn_t, lstm_t)
            fused = torch.softmax(logits, dim=-1).squeeze().numpy()
        else:
            fused = self.cnn_w * cnn_probs + self.lstm_w * lstm_probs
            normal_idx = CLASS_KEYS.index("normals")
            mel_idx = CLASS_KEYS.index("mel")
            bcc_idx = CLASS_KEYS.index("bcc")
            
            if lstm_probs[mel_idx] > 0.60:
                fused[mel_idx] = (0.20 * cnn_probs[mel_idx]) + (0.80 * lstm_probs[mel_idx])
            
            if lstm_probs[bcc_idx] > 0.60:
                fused[bcc_idx] = (0.20 * cnn_probs[bcc_idx]) + (0.80 * lstm_probs[bcc_idx])
                
            elif cnn_probs[normal_idx] > 0.80 and lstm_probs[mel_idx] < 0.30:
                fused[normal_idx] = (0.90 * cnn_probs[normal_idx]) + (0.10 * lstm_probs[normal_idx])
            fused /= fused.sum()
        return fused

    def predict(
        self,
        image: Image.Image | None = None,
        answers: Dict | None = None,
        top_k: int = 3,
    ) -> Dict:
        answers = answers or {}

        if image is not None:
            cnn_probs = self._run_cnn(image)
        else:
            cnn_probs = np.ones(NUM_CLASSES) / NUM_CLASSES   # uniform prior

        if answers:
            lstm_probs = self._run_lstm(answers)
        else:
            lstm_probs = np.ones(NUM_CLASSES) / NUM_CLASSES

        if image is not None and answers:
            fused_probs = self._fuse(cnn_probs, lstm_probs)
        elif image is not None:
            fused_probs = cnn_probs
        else:
            fused_probs = lstm_probs

        top_idx = int(np.argmax(fused_probs))
        top_key = CLASS_KEYS[top_idx]
        top_name = CLASS_NAMES[top_idx]

        sym_kw = symptom_keywords_from_answers(answers)
        card = build_response_card(
            class_key=top_key,
            cnn_confidence=float(cnn_probs[top_idx]),
            lstm_risk=float(lstm_probs[top_idx]),
            highlighted_symptoms=sym_kw,
        )

        sorted_idx = np.argsort(fused_probs)[::-1]
        alternatives: List[Dict] = []
        for i in sorted_idx[1: top_k + 1]:
            key = CLASS_KEYS[i]
            info = get_disease_info(key)
            alternatives.append({
                "rank": len(alternatives) + 2,
                "key": key,
                "full_name": info.get("full_name", CLASS_NAMES[i]),
                "fused_confidence": round(float(fused_probs[i]), 4),
                "urgency": info.get("urgency", "unknown"),
            })

        prob_table = [
            {
                "class": CLASS_KEYS[i],
                "name": CLASS_NAMES[i],
                "cnn": round(float(cnn_probs[i]), 4),
                "symptom_risk": round(float(lstm_probs[i]), 4),
                "fused": round(float(fused_probs[i]), 4),
            }
            for i in range(NUM_CLASSES)
        ]
        prob_table.sort(key=lambda x: -x["fused"])

        card["primary_prediction"] = {
            "rank": 1,
            "key": top_key,
            "full_name": top_name,
            "fused_confidence": round(float(fused_probs[top_idx]), 4),
        }
        card["alternatives"] = alternatives
        card["probability_table"] = prob_table
        card["mode"] = (
            "multimodal" if (image is not None and answers)
            else ("image_only" if image is not None else "symptom_only")
        )

        return card


_predictor: DermPredictor | None = None


def get_predictor(
    cnn_path: str = "skin_cancer_resnet18.pth",
    lstm_path: str = "symptom_lstm.pth",
    fusion_path: str = "fusion_mlp.pth",
    device: str = "cpu",
) -> DermPredictor:
    global _predictor
    if _predictor is None:
        _predictor = DermPredictor.from_paths(
            cnn_path=cnn_path,
            lstm_path=lstm_path if os.path.isfile(lstm_path) else None,
            fusion_path=fusion_path if os.path.isfile(fusion_path) else None,
            device=device,
        )
    return _predictor
