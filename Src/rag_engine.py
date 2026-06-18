from __future__ import annotations
import math
import re
from typing import Dict, List, Tuple

KNOWLEDGE_BASE: Dict[str, Dict] = {
    "akiec": {
        "full_name": "Actinic Keratoses (Solar Keratoses)",
        "icd10": "L57.0",
        "wikipedia_slug": "Actinic_keratosis",
        "overview": (
            "Actinic keratoses (AK), also known as solar keratoses, are rough, scaly, crusty, or hyperkeratotic patches "
            "on the skin caused by years of chronic ultraviolet (UV) radiation exposure. They are considered pre-cancerous "
            "lesions and form in the epidermis. If left untreated, a percentage of these lesions can evolve into squamous "
            "cell carcinoma (SCC), a malignant and potentially invasive form of skin cancer."
        ),
        "red_flags": [
            "Rapid increase in size, thickness, or elevation",
            "Spontaneous bleeding, oozing, or ulceration",
            "Persistent soreness, pain, or sharp tenderness",
            "Hardening, induration, or a fleshy base developing under the crust",
        ],
        "symptoms": [
            "Rough, dry, scaly patch of skin that feels like sandpaper",
            "Flat-to-slightly raised papule or plaque",
            "Colour ranging from pink to red to brown, or flesh-coloured",
            "Localized itching, burning, prickling, or tenderness",
            "Development of a hyperkeratotic horn or wart-like surface in advanced cases",
        ],
        "treatment": [
            "Cryotherapy (liquid nitrogen freezing / cryosurgery)",
            "Topical antineoplastic creams: 5-fluorouracil (5-FU), imiquimod",
            "Photodynamic therapy (PDT) using aminolevulinic acid",
            "Chemical peels or laser resurfacing for widespread field cancerization",
        ],
        "risk_factors": ["Prolonged cumulative UV exposure", "Fair skin (Fitzpatrick I-II)", "Age over 40", "Immunosuppression"],
        "urgency": "moderate",
        "specialist": "Dermatologist",
    },
    "bcc": {
        "full_name": "Basal Cell Carcinoma",
        "icd10": "C44",
        "wikipedia_slug": "Basal-cell_carcinoma",
        "overview": (
            "Basal cell carcinoma (BCC) is the most common and frequently diagnosed form of skin cancer, arising from the basal "
            "cells in the deepest layer of the epidermis. It is a slow-growing malignancy that is locally destructive and rarely "
            "metastasises to other organs. It often presents as a pearly, waxy, or translucent papule with telangiectasia (visible "
            "blood vessels) on sun-damaged skin, particularly on the head and neck."
        ),
        "red_flags": [
            "A bleeding or oozing sore that won't heal, or heals and repeatedly re-ulcerates",
            "A persistent red patch or irritated area that frequently crusts over",
            "A shiny bump or nodule that appears pearly or translucent",
            "A pink growth with slightly elevated rolled edges and a crusted indentation in the centre",
        ],
        "symptoms": [
            "Pearly, waxy, or translucent bump, often with tiny surface blood vessels",
            "Flat, flesh-coloured or brown scar-like lesion (morpheaform BCC) with indistinct borders",
            "Easily induced bleeding or scabbing from minor trauma (like towel drying)",
            "Pigmented areas that can mimic melanoma but possess a smooth, raised border",
        ],
        "treatment": [
            "Surgical excision with primary closure",
            "Mohs micrographic surgery for high-risk or facial areas",
            "Radiation therapy for non-surgical candidates",
            "Topical imiquimod or 5-FU for superficial BCC subtypes",
            "Targeted hedgehog pathway inhibitors (vismodegib) for advanced cases",
        ],
        "risk_factors": ["Intense episodic UV exposure (sunburns)", "Previous therapeutic radiation", "Immunosuppression", "Arsenic exposure"],
        "urgency": "high",
        "specialist": "Dermatologist / Mohs Surgeon",
    },
    "bkl": {
        "full_name": "Benign Keratosis-like Lesions",
        "icd10": "L82",
        "wikipedia_slug": "Seborrheic_keratosis",
        "overview": (
            "Benign keratosis-like lesions encompass seborrhoeic keratoses (SK) and solar lentigines. These are non-cancerous, "
            "harmless epidermal hyperproliferation growths that are exceedingly common in older adults. They frequently look like "
            "dark, waxy, 'stuck-on' warty plaques. Despite their sometimes alarming, melanoma-like appearance, they have absolutely "
            "no potential to progress into malignancy."
        ),
        "red_flags": [
            "Sudden, eruptive appearance of hundreds of itchy lesions (Leser-Trélat sign), which may rarely indicate internal malignancy",
            "Rapid change in colour, asymmetry, or shape of a single isolated lesion",
            "Spontaneous bleeding without any rubbing or trauma",
        ],
        "symptoms": [
            "Waxy, pasted-on, or stuck-on appearance on the skin surface",
            "Colouring varies widely from light tan to deep black",
            "Round or oval shape with well-demarcated borders",
            "Slightly elevated plaque with a verrucous (scaly, warty) texture",
            "Horn cysts (tiny keratin plugs) visible under magnification",
        ],
        "treatment": [
            "No medical treatment required; purely cosmetic",
            "Cryotherapy (liquid nitrogen) if irritated by clothing or aesthetically bothersome",
            "Curettage or shave excision for thicker plaques",
            "Electrodesiccation",
        ],
        "risk_factors": ["Advancing age", "Genetic predisposition", "Prolonged cumulative sun exposure"],
        "urgency": "low",
        "specialist": "Dermatologist (reassurance visit)",
    },
    "df": {
        "full_name": "Dermatofibroma",
        "icd10": "D23",
        "wikipedia_slug": "Dermatofibroma",
        "overview": (
            "Dermatofibromas are common, benign, firm, raised fibrohistiocytic skin nodules that most frequently appear on the "
            "lower extremities (legs). They represent a localized proliferation of fibroblasts and macrophages, often triggered "
            "by a minor trauma like an insect bite or a splinter. They are harmless but can persist indefinitely and may be "
            "slightly tender or itchy."
        ),
        "red_flags": [
            "Rapidly increasing size or unusual continuous growth",
            "Severe pain or worsening tenderness that disrupts sleep",
            "Spontaneous ulceration or breakdown of the overlying skin",
        ],
        "symptoms": [
            "Small, firm, hard nodule or bump (typically under 1 cm in diameter)",
            "Colour varies from pink, red, and purple to grey or hyperpigmented brown",
            "Often slightly tender when firmly squeezed or rubbed",
            "Dimples inward when pinched from the sides (positive Fitzpatrick sign or dimple sign)",
        ],
        "treatment": [
            "Observation and reassurance; intervention usually unnecessary",
            "Surgical excision (including deep margins) if highly symptomatic or cosmetically unacceptable",
            "Intralesional corticosteroid injections to flatten a protuberant lesion",
        ],
        "risk_factors": ["Minor skin injuries or trauma", "Insect bites or folliculitis", "Female sex (slightly higher prevalence)"],
        "urgency": "low",
        "specialist": "Dermatologist",
    },
    "mel": {
        "full_name": "Melanoma",
        "icd10": "C43",
        "wikipedia_slug": "Melanoma",
        "overview": (
            "Melanoma is the most aggressive and deadly form of skin cancer. It originates in the melanocytes (pigment-producing "
            "cells) and has a high propensity to metastasise rapidly to lymph nodes and internal organs if not caught early. Early "
            "clinical detection is absolutely critical. Lesions are evaluated clinically using the ABCDE rule: Asymmetry, Border "
            "irregularity, Colour variation, Diameter (>6mm), and Evolution (any change over time)."
        ),
        "red_flags": [
            "Asymmetrical mole where one half does not match the other",
            "Irregular, ragged, notched, or blurred borders leaking pigment into surrounding skin",
            "Multiple shades of brown, black, red, blue, or white within a single lesion",
            "Diameter greater than 6 mm (roughly the size of a pencil eraser), though some can be smaller",
            "Evolution: changing rapidly in size, shape, elevation, or colour over weeks or months",
            "Symptoms of itching, severe tenderness, oozing, or spontaneous bleeding",
        ],
        "symptoms": [
            "A new, unusual mole or a preexisting nevus that noticeably changes morphology",
            "A lesion with wildly irregular, chaotic edges",
            "Erythema, redness, or swelling extending beyond the lesion's original boundary",
            "Sensory changes: onset of persistent itching, tenderness, or pain",
            "Surface breakdown: scaling, oozing, bleeding, or the appearance of a new nodular bump",
        ],
        "treatment": [
            "Immediate surgical excision with wide anatomical margins (primary treatment)",
            "Sentinel lymph node biopsy (SLNB) for staging in thicker tumours",
            "Immunotherapy (checkpoint inhibitors): pembrolizumab, nivolumab",
            "Targeted molecular therapy: BRAF/MEK inhibitors (vemurafenib, trametinib) for mutated tumours",
            "Systemic chemotherapy or radiation therapy for metastatic, widespread disease",
        ],
        "risk_factors": [
            "History of severe, blistering sunburns",
            "Strong family history of melanoma",
            "Presence of numerous atypical or dysplastic nevi",
            "Fair skin, blonde/red hair, light eyes (Fitzpatrick I-II)",
            "Immunocompromised status",
        ],
        "urgency": "critical",
        "specialist": "Dermatologist / Surgical Oncologist – URGENT referral",
    },
    "nv": {
        "full_name": "Melanocytic Nevi (Normal Moles)",
        "icd10": "D22",
        "wikipedia_slug": "Melanocytic_nevus",
        "overview": (
            "Melanocytic nevi, universally known as moles, are extremely common, completely benign localized clusters or "
            "nests of melanocytes. The average adult has between 10 and 40 nevi. While benign in their static state, any "
            "dynamic change in a mole's appearance requires evaluation to rule out malignant transformation or dysplastic "
            "progression toward melanoma."
        ),
        "red_flags": [
            "Any display of the ABCDE criteria (Asymmetry, Border irregularity, Colour variegation, Diameter >6mm, Evolution)",
            "A mole present since childhood that suddenly begins changing rapidly",
            "The 'Ugly Duckling' sign: a mole that looks completely different from all other moles on the patient's body",
            "Having more than 50-100 moles, which drastically raises baseline melanoma risk",
        ],
        "symptoms": [
            "Small, typically uniformly coloured macule or papule (tan, brown, black, or pink)",
            "Perfectly round or oval shape with smooth, sharply defined borders",
            "Generally flat (junctional nevus) or slightly, evenly raised (compound/intradermal nevus)",
            "Stable size, typically remaining less than 6 mm in diameter for years",
        ],
        "treatment": [
            "No treatment required; clinical observation and self-monitoring",
            "Dermoscopy and digital mapping for patients with multiple atypical nevi",
            "Excisional biopsy with histology if suspicious changes or atypia are clinically noted",
        ],
        "risk_factors": ["Cumulative sun exposure in childhood", "Genetics", "High total body nevus count"],
        "urgency": "low",
        "specialist": "Dermatologist (routine annual skin check)",
    },
    "vasc": {
        "full_name": "Vascular Lesions",
        "icd10": "D18",
        "wikipedia_slug": "Vascular_anomaly",
        "overview": (
            "Vascular lesions represent a diverse group of benign anomalies arising from abnormal blood vessel growth, "
            "proliferation, or dilation. This class includes cherry angiomas, infantile haemangiomas, angiokeratomas, "
            "pyogenic granulomas, and spider telangiectasias. While mostly harmless, variants like pyogenic granulomas "
            "can exhibit rapid exophytic growth and bleed profusely with minimal trauma."
        ),
        "red_flags": [
            "Excessive, unprovoked, or difficult-to-stop haemorrhaging (bleeding)",
            "Explosive, rapid outward growth of a red, fleshy vascular nodule",
            "Association with a deeper, underlying pulsatile mass or cardiovascular abnormality",
        ],
        "symptoms": [
            "Bright cherry red, purple, or dark blue discolouration on the skin",
            "Soft, compressible, sometimes lobulated nodule (e.g., haemangiomas)",
            "A central red punctum with radiating spider-like capillary vessels",
            "Friable surface that bleeds, crusts, and oozes easily when traumatised",
        ],
        "treatment": [
            "Observation (many infantile haemangiomas involute and disappear spontaneously)",
            "Oral propranolol or topical timolol for problematic, vision-obstructing infantile haemangiomas",
            "Pulsed-dye laser therapy for superficial vascular malformations",
            "Shave excision with electrocautery or surgical removal for frequently bleeding pyogenic granulomas",
            "Sclerotherapy for larger, deeper vascular venous malformations",
        ],
        "risk_factors": ["Prematurity or low birth weight (haemangiomas)", "Pregnancy/hormonal changes", "Trauma (pyogenic granuloma)"],
        "urgency": "low-moderate",
        "specialist": "Dermatologist / Vascular specialist",
    },
    "acne": {
        "full_name": "Acne Vulgaris",
        "icd10": "L70",
        "wikipedia_slug": "Acne",
        "overview": (
            "Acne vulgaris is a widespread inflammatory skin condition involving the pilosebaceous units (hair follicles and "
            "sebaceous glands). It occurs when pores become clogged with excess sebum and dead skin cells, leading to "
            "bacterial overgrowth (Cutibacterium acnes) and subsequent inflammation. It primarily affects areas with high "
            "oil gland density such as the face, chest, shoulders, and back."
        ),
        "red_flags": [
            "Deep, painful cystic or nodular breakouts that risk permanent scarring",
            "Sudden, severe onset of acne in adulthood, which may indicate an underlying endocrine/hormonal disorder (e.g., PCOS)",
            "Signs of systemic infection alongside severe acne (fever, joint pain - indicative of Acne Fulminans)",
        ],
        "symptoms": [
            "Open comedones (blackheads) and closed comedones (whiteheads)",
            "Erythematous papules (small red bumps) and pustules (pus-filled pimples)",
            "Large, firm, painful subcutaneous nodules and cysts",
            "Post-inflammatory hyperpigmentation (dark spots left after healing)",
            "Oily skin texture and localized tenderness",
        ],
        "treatment": [
            "Topical retinoids (tretinoin, adapalene) to prevent clogged pores",
            "Benzoyl peroxide and topical antibiotics (clindamycin) to reduce bacteria",
            "Oral antibiotics (doxycycline, minocycline) for moderate inflammatory acne",
            "Hormonal therapy (spironolactone, oral contraceptives) for females",
            "Oral isotretinoin (Accutane) for severe, recalcitrant, or nodulocystic acne",
        ],
        "risk_factors": ["Puberty and hormonal fluctuations", "Genetics", "High glycemic index diet", "Occlusive cosmetics"],
        "urgency": "low",
        "specialist": "Dermatologist",
    },
    "dermat": {
        "full_name": "Contact / Allergic Dermatitis",
        "icd10": "L23",
        "wikipedia_slug": "Contact_dermatitis",
        "overview": (
            "Dermatitis (specifically contact or allergic dermatitis) is an acute or chronic inflammatory reaction of the skin "
            "triggered by direct contact with an irritant substance or an allergen. It results in a localized, highly pruritic "
            "rash. Irritant contact dermatitis involves physical damage to the skin barrier (e.g., harsh soaps), while allergic "
            "contact dermatitis is an immune hypersensitivity response (e.g., poison ivy, nickel)."
        ),
        "red_flags": [
            "Rapid spread of the rash covering large portions of the body",
            "Signs of secondary bacterial infection (honey-coloured crusts, pus, extreme warmth, fever)",
            "Involvement of the face, eyes, or mucous membranes, or difficulty breathing (anaphylaxis risk)",
            "Intensely painful blistering that mimics a severe burn",
        ],
        "symptoms": [
            "Sharply demarcated red, erythematous rash confined to the area of exposure",
            "Intense, persistent pruritus (itching) and burning sensation",
            "Dry, cracked, scaly, or thickened skin",
            "Formation of vesicles and bullae (blisters) that may ooze fluid and crust over",
            "Swelling and localized edema",
        ],
        "treatment": [
            "Identification and strict avoidance of the offending trigger/allergen",
            "Topical corticosteroids (hydrocortisone, clobetasol) to reduce acute inflammation",
            "Systemic oral corticosteroids (prednisone) for severe, widespread reactions",
            "Emollients and barrier repair creams to restore skin integrity",
            "Oral antihistamines to alleviate severe itching and improve sleep",
        ],
        "risk_factors": ["Occupational exposure (chemicals, wet work)", "History of allergies", "Compromised skin barrier"],
        "urgency": "low-moderate",
        "specialist": "Dermatologist / Allergist",
    },
    "eczema": {
        "full_name": "Atopic Dermatitis (Eczema)",
        "icd10": "L20",
        "wikipedia_slug": "Atopic_dermatitis",
        "overview": (
            "Atopic dermatitis, commonly known as eczema, is a chronic, relapsing, highly pruritic inflammatory skin condition "
            "linked to a compromised epidermal barrier and an overactive immune system. It frequently begins in childhood and "
            "is part of the 'atopic triad' alongside asthma and allergic rhinitis. It leads to incredibly dry, sensitive skin "
            "that is prone to flare-ups and secondary infections."
        ),
        "red_flags": [
            "Eczema herpeticum: sudden worsening with punched-out viral blisters (requires urgent antivirals)",
            "Weeping, yellow-crusted lesions indicating secondary Staph aureus bacterial infection",
            "Unrelenting itching that completely prevents sleep or normal daily functioning",
        ],
        "symptoms": [
            "Intense, sometimes unbearable pruritus (the 'itch that rashes')",
            "Dry, sensitive, visibly inflamed red or brownish-grey skin patches",
            "Typically found in flexural areas (creases of the elbows, behind the knees, neck)",
            "Lichenification: thickened, leathery, cracked skin resulting from chronic scratching",
            "Small, raised bumps that may leak clear fluid and crust over when scratched",
        ],
        "treatment": [
            "Aggressive daily moisturization with thick, fragrance-free emollients/ointments",
            "Topical corticosteroids during acute inflammatory flare-ups",
            "Topical calcineurin inhibitors (tacrolimus) or PDE4 inhibitors for sensitive areas",
            "Biologics (dupilumab) or JAK inhibitors for moderate-to-severe systemic cases",
            "Bleach baths to reduce bacterial load and prevent secondary infections",
        ],
        "risk_factors": ["Personal or family history of atopy (asthma, hay fever)", "Filaggrin gene mutations", "Dry climates"],
        "urgency": "low-moderate",
        "specialist": "Dermatologist / Immunologist",
    },
    "normal": {
        "full_name": "Healthy / Normal Skin",
        "icd10": "None",
        "wikipedia_slug": "Human_skin",
        "overview": (
            "The presented image and symptom profile suggest healthy, normal skin without any immediate indications of "
            "malignancy, significant inflammation, or pathological dermatological disease. The skin barrier appears intact, "
            "and there are no focal lesions demonstrating dysplastic or concerning architectural features."
        ),
        "red_flags": [
            "Any future emergence of a new, rapidly growing, or bleeding lesion",
            "Any existing mole that begins to change in Asymmetry, Border, Colour, or Size (ABCDEs)",
            "The development of a persistent, localized, unexplained rash or ulcer",
        ],
        "symptoms": [
            "Absence of scaling, erythema (redness), or induration",
            "Uniform or historically stable pigmentation",
            "No spontaneous bleeding, weeping, or crusting",
            "Asymptomatic (no pain, pruritus, or tenderness)",
        ],
        "treatment": [
            "No medical or surgical intervention is required",
            "Continue standard preventative care and observation",
            "Routine use of broad-spectrum SPF 30+ sunscreen daily",
            "Regular self-examinations to monitor for any new changes",
        ],
        "risk_factors": ["Failure to use sun protection", "Neglecting routine skin checks"],
        "urgency": "none",
        "specialist": "None (Routine checkups)",
    },
}

_SLUG_MAP = {
    "akiec": "akiec",
    "bcc": "bcc",
    "bkl": "bkl",
    "df": "df",
    "mel": "mel",
    "nv": "nv",
    "vasc": "vasc",
    "acne": "acne",
    "dermat": "dermat",
    "eczema": "eczema",
    "normals": "normal",
}

def _tokenise(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


def _tf(tokens: List[str]) -> Dict[str, float]:
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    n = len(tokens) or 1
    return {k: v / n for k, v in freq.items()}


def _idf(corpus_tokens: List[List[str]], vocab: List[str]) -> Dict[str, float]:
    N = len(corpus_tokens)
    return {
        w: math.log((N + 1) / (1 + sum(1 for doc in corpus_tokens if w in doc)))
        for w in vocab
    }


def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    keys = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in keys)
    norm_a = math.sqrt(sum(v ** 2 for v in a.values())) or 1e-9
    norm_b = math.sqrt(sum(v ** 2 for v in b.values())) or 1e-9
    return dot / (norm_a * norm_b)


def _build_doc(entry: Dict) -> str:
    parts = [
        entry["full_name"],
        entry["overview"],
        " ".join(entry["symptoms"]),
        " ".join(entry["red_flags"]),
        " ".join(entry["risk_factors"]),
    ]
    return " ".join(parts)


_CORPUS: List[Tuple[str, str]] = [
    (key, _build_doc(entry)) for key, entry in KNOWLEDGE_BASE.items()
]
_CORPUS_TOKENS = [_tokenise(doc) for _, doc in _CORPUS]
_VOCAB = list({w for tokens in _CORPUS_TOKENS for w in tokens})
_IDF = _idf(_CORPUS_TOKENS, _VOCAB)
_DOC_TFIDF = [
    {w: tf * _IDF.get(w, 0) for w, tf in _tf(tokens).items()}
    for tokens in _CORPUS_TOKENS
]


def retrieve(query: str, top_k: int = 1) -> List[Tuple[str, Dict, float]]:
    
    q_tokens = _tokenise(query)
    q_tfidf = {w: tf * _IDF.get(w, 0) for w, tf in _tf(q_tokens).items()}

    scores = [
        (_CORPUS[i][0], KNOWLEDGE_BASE[_CORPUS[i][0]], _cosine(q_tfidf, doc_vec))
        for i, doc_vec in enumerate(_DOC_TFIDF)
    ]
    scores.sort(key=lambda x: -x[2])
    return scores[:top_k]


def get_disease_info(class_key: str) -> Dict:
    key = _SLUG_MAP.get(class_key.lower(), class_key.lower())
    return KNOWLEDGE_BASE.get(key, {})


def build_response_card(
    class_key: str,
    cnn_confidence: float,
    lstm_risk: float,
    highlighted_symptoms: List[str] | None = None,
) -> Dict:
    entry = get_disease_info(class_key)
    if not entry:
        return {"error": f"Unknown class: {class_key}"}

    fused = round(0.60 * cnn_confidence + 0.40 * lstm_risk, 4)

    urgency = entry["urgency"]
    if lstm_risk > 0.6 and urgency in ("low", "moderate"):
        urgency = "elevated – " + urgency

    matched_flags: List[str] = []
    if highlighted_symptoms:
        for flag in entry["red_flags"]:
            for sym in highlighted_symptoms:
                if sym.lower() in flag.lower():
                    matched_flags.append(flag)
                    break

    wikipedia_url = (
        f"https://en.wikipedia.org/wiki/{entry['wikipedia_slug']}"
        if entry.get("wikipedia_slug")
        else None
    )

    return {
        "disease": {
            "key": class_key,
            "full_name": entry["full_name"],
            "icd10": entry["icd10"],
            "wikipedia_url": wikipedia_url,
        },
        "confidence": {
            "cnn": round(cnn_confidence, 4),
            "symptom_risk": round(lstm_risk, 4),
            "fused": fused,
        },
        "urgency": urgency,
        "specialist": entry["specialist"],
        "overview": entry["overview"],
        "symptoms": entry["symptoms"],
        "red_flags": entry["red_flags"],
        "matched_red_flags": matched_flags,
        "treatment_options": entry["treatment"],
        "risk_factors": entry["risk_factors"],
        "disclaimer": (
            "This analysis is AI-generated and must NOT replace professional "
            "medical advice. Please consult a qualified dermatologist."
        ),
    }


def symptom_keywords_from_answers(answers: Dict) -> List[str]:
    kw: List[str] = []
    if answers.get("pain", 0) >= 3:
        kw.append("pain")
    if answers.get("itching"):
        kw.append("itching")
    if answers.get("bleeding"):
        kw.append("bleeding")
    if answers.get("duration_weeks", 0) >= 8:
        kw.append("persistent")
    if answers.get("growth_speed", 0) >= 2:
        kw.append("rapidly growing")
    if answers.get("family_history"):
        kw.append("family history")
    if answers.get("color_change"):
        kw.append("colour change")
    return kw


if __name__ == "__main__":
    results = retrieve("bleeding itching growing mole irregular border")
    for key, entry, score in results:
        print(f"  {key}: {entry['full_name']} (score={score:.3f})")

    card = build_response_card("mel", cnn_confidence=0.72, lstm_risk=0.81)
    import json
    print(json.dumps(card, indent=2))