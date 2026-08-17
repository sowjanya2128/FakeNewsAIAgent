
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from web_search import search_evidence
from nli import verify_claim


# ============================================================
# RoBERTa Fake News Model
# ============================================================

MODEL_PATH = "./roberta_clean"

print("Loading RoBERTa model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

print("✅ RoBERTa model loaded")


def predict_news(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    prediction = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = (
        probabilities[0][prediction].item()
        * 100
    )

    if prediction == 0:

        result = "FAKE NEWS"

    else:

        result = "REAL NEWS"

    return result, confidence


# ============================================================
# Complete Fact Verification Pipeline
# ============================================================

def verify_news_claim(claim, max_evidence=5):

    # --------------------------------------------------------
    # 1. RoBERTa prediction
    # --------------------------------------------------------

    news_result, news_confidence = predict_news(
        claim
    )

    # --------------------------------------------------------
    # 2. Search web evidence
    # --------------------------------------------------------

    evidence_results = search_evidence(
        claim,
        max_results=max_evidence
    )

    # --------------------------------------------------------
    # 3. Run DeBERTa NLI on each evidence result
    # --------------------------------------------------------

    verified_evidence = []

    for evidence in evidence_results:

        evidence_text = evidence.get(
            "snippet",
            ""
        )

        if not evidence_text:

            continue

        label, confidence = verify_claim(
            claim,
            evidence_text
        )

        verified_evidence.append(
            {
                "title": evidence.get(
                    "title",
                    ""
                ),
                "snippet": evidence_text,
                "url": evidence.get(
                    "url",
                    ""
                ),
                "nli_label": label,
                "nli_confidence": confidence
            }
        )

    # --------------------------------------------------------
    # 4. Calculate final verification result
    # --------------------------------------------------------

    if not verified_evidence:

        final_result = "UNVERIFIED"

    else:

        entailments = sum(
            1
            for item in verified_evidence
            if item["nli_label"] == "ENTAILMENT"
        )

        contradictions = sum(
            1
            for item in verified_evidence
            if item["nli_label"] == "CONTRADICTION"
        )

        if entailments > contradictions:

            final_result = "SUPPORTED"

        elif contradictions > entailments:

            final_result = "CONTRADICTED"

        else:

            final_result = "UNVERIFIED"

    return {
        "news_result": news_result,
        "news_confidence": news_confidence,
        "evidence": verified_evidence,
        "final_result": final_result
    }
