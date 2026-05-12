from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset

from manual_eval import (
    manual_predict,
    compute_classification_report_from_arrays,
)

from calibration import (
    reliability_diagram,
    expected_calibration_error,
    plot_reliability,
)

model = AutoModelForSequenceClassification.from_pretrained("./model")
tokenizer = AutoTokenizer.from_pretrained("./model")

dataset = load_dataset("imdb")

texts = dataset["test"]["text"][:500]
labels = dataset["test"]["label"][:500]

preds, probs = manual_predict(model, tokenizer, texts)

report = compute_classification_report_from_arrays(labels, preds)

print(report)

centers, accs, counts = reliability_diagram(probs, labels)

ece = expected_calibration_error(probs, labels)

print("ECE:", ece)

plot_reliability(
    centers,
    accs,
    counts,
    "figures/reliability-diagram.png",
)