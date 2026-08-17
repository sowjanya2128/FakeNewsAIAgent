
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

print("Loading DeBERTa NLI model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

model.eval()

print("DeBERTa NLI model loaded")

LABELS = {
    0: "ENTAILMENT",
    1: "NEUTRAL",
    2: "CONTRADICTION"
}


def verify_claim(claim, evidence):
    """
    Compare a claim against one piece of evidence.

    Returns:
        label, confidence
    """

    inputs = tokenizer(
        evidence,
        claim,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    predicted_id = torch.argmax(
        probabilities
    ).item()

    confidence = (
        probabilities[predicted_id].item() * 100
    )

    label = LABELS[predicted_id]

    return label, confidence
