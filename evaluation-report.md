# Module 7 Week A — Lab Evaluation Report

## Dataset
The dataset contains 7,472 app reviews collected from multiple mobile applications.
The task is 3-class sentiment classification: negative, neutral, and positive.

## Model and hyperparameters
- Backbone: distilbert-base-uncased
- Number of labels: 3
- Learning rate: 5e-5
- Epochs: 2
- Batch size: 8
- Max length: 128
- Seed: 42
- Training time: ~17 minutes

## Metrics on the test split

| Metric | Value |
|---|---|
| Accuracy | 0.6361 |
| Macro-F1 | 0.6353 |

| Class | F1 | Precision | Recall |
|---|---|---|---|
| Negative | 0.72 | 0.72 | 0.72 |
| Neutral | 0.49 | 0.47 | 0.52 |
| Positive | 0.69 | 0.74 | 0.65 |

## Confusion matrix

| True \ Pred | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | 359 | 125 | 15 |
| Neutral | 110 | 243 | 110 |
| Positive | 30 | 154 | 349 |

## Three qualitative error examples

### Example 1
- Gold label: Neutral
- Predicted label: Negative
- Reason:
The review included emotionally negative words even though the overall tone was neutral.

### Example 2
- Gold label: Positive
- Predicted label: Neutral
- Reason:
The sentence had mixed sentiment and lacked strong positive cues.

### Example 3
- Gold label: Neutral
- Predicted label: Positive
- Reason:
The model over-focused on positive keywords despite balanced wording.

## Hugging Face Hub model URL

https://huggingface.co/Shahdgunimah7/m7-app-review-sentiment