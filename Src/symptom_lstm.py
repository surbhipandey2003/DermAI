import os
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List

# ── Class metadata (Must match CNN alphabetical order) ────────────────────────
CLASS_NAMES: List[str] = [
    "Acne Vulgaris (acne)",
    "Actinic keratoses (akiec)",
    "Basal cell carcinoma (bcc)",
    "Benign keratosis-like lesions (bkl)",
    "Contact Dermatitis (dermat)",
    "Dermatofibroma (df)",
    "Atopic Dermatitis / Eczema (eczema)",
    "Melanoma (mel)",
    "Normal Skin (normal)",
    "Melanocytic nevi (nv)",
    "Vascular lesions (vasc)",
]

NUM_CLASSES = len(CLASS_NAMES)
NUM_QUESTIONS = 7
RISK_WEIGHTS = torch.tensor([
    #Q– pain
    [0.4,  0.3,  0.4,  0.1,  0.4,  0.5,  0.3,  0.5,  0.0,  0.1,  0.4],
    #Q – itching
    [0.2,  0.6,  0.3,  0.4,  0.8,  0.2,  0.9,  0.4,  0.0,  0.2,  0.2],
    #Q – bleeding
    [0.1,  0.5,  0.6,  0.2,  0.2,  0.3,  0.2,  0.8,  0.0,  0.1,  0.5],
    #Q – duration (longer = more concerning)
    [0.4,  0.4,  0.5,  0.3,  0.2,  0.3,  0.6,  0.7,  0.0,  0.2,  0.3],
    #Q – growth speed
    [0.5,  0.5,  0.6,  0.2,  0.6,  0.2,  0.4,  0.9,  0.0,  0.1,  0.3],
    #Q – family history
    [0.4,  0.3,  0.4,  0.2,  0.3,  0.1,  0.6,  0.8,  0.0,  0.3,  0.1],
    #Q – color change
    [0.3,  0.4,  0.5,  0.3,  0.5,  0.2,  0.4,  0.9,  0.0,  0.2,  0.3],
], dtype=torch.float32)


#Model
class SymptomLSTM(nn.Module):
    def __init__(
        self,
        num_questions: int = NUM_QUESTIONS,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)          
        last = out[:, -1, :]           
        last = self.norm(last)
        return self.head(last)         


def vectorise_answers(answers: Dict) -> torch.Tensor:
    vec = [
        answers.get("pain", 0) / 5.0,
        float(answers.get("itching", 0)),
        float(answers.get("bleeding", 0)),
        min(answers.get("duration_weeks", 0), 52) / 52.0,
        answers.get("growth_speed", 0) / 3.0,
        float(answers.get("family_history", 0)),
        float(answers.get("color_change", 0)),
    ]
    arr = torch.tensor(vec, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)  
    return arr


def rule_based_risk(answers: Dict) -> torch.Tensor:
    vec = vectorise_answers(answers).squeeze()  # (7,)
    risk = (RISK_WEIGHTS * vec.unsqueeze(1)).mean(dim=0)  # (11,)
    return torch.softmax(risk, dim=0)


def load_lstm(model_path: str | None = None, device: str = "cpu") -> SymptomLSTM:
    model = SymptomLSTM()
    if model_path and os.path.isfile(model_path):
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
        print(f"[LSTM] Loaded weights from {model_path}")
    else:
        print("[LSTM] No weights file found – using rule-based risk scoring.")
    model.eval()
    return model.to(device)


@torch.no_grad()
def predict_symptoms(
    answers: Dict,
    lstm_model: SymptomLSTM | None = None,
    use_rule_fallback: bool = True,
) -> np.ndarray:
    
    rule_probs = rule_based_risk(answers).numpy()

    if lstm_model is None or use_rule_fallback:
        return rule_probs

    x = vectorise_answers(answers)
    logits = lstm_model(x)                      
    lstm_probs = torch.softmax(logits, dim=-1).squeeze().numpy()
    
    # Blend 50/50
    blended = 0.5 * rule_probs + 0.5 * lstm_probs
    return blended / blended.sum()


if __name__ == "__main__":
    sample = {
        "pain": 2,
        "itching": 1,
        "bleeding": 1,
        "duration_weeks": 20,
        "growth_speed": 2,
        "family_history": 1,
        "color_change": 1,
    }
    probs = predict_symptoms(sample)
    for name, p in zip(CLASS_NAMES, probs):
        print(f"  {name:40s} → {p:.3f}")