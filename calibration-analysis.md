# Calibration Analysis

## Reliability diagram interpretation
The reliability diagram showed that the model was poorly calibrated in several confidence ranges. The model appeared especially over-confident in medium-confidence buckets. For example, the 0.4–0.5 confidence bucket achieved empirical accuracy around 0.23 despite confidence near 0.45. Similarly, the 0.6–0.7 bucket showed low empirical accuracy compared to the predicted confidence.
The highest-confidence buckets (0.8–1.0) were closer to the perfect calibration line, with empirical accuracy near 0.9–1.0. However, lower and medium-confidence regions showed significant mismatch between confidence and actual correctness.
Overall, the diagram suggests that the model’s probability estimates are not consistently reliable, especially for uncertain predictions.

## Expected Calibration Error
The model achieved an Expected Calibration Error (ECE) of approximately 0.265.
This means that the model’s predicted confidence differed from its true empirical accuracy by about 26.5 percentage points on average. An ECE this high indicates that the model’s confidence scores are not fully trustworthy for production use without additional calibration improvements.

## A specific calibration pattern
One clear calibration pattern was strong bias toward class 0. The classification report showed that the model achieved recall of 0.44 for class 0, while precision, recall, and F1 scores for classes 1 and 2 were all 0.0.
This suggests that the model became over-confident in predicting the majority or most familiar class while failing to generalize properly to other classes. This likely happened because the fine-tuned DistilBERT model was trained on a limited dataset and learned imbalanced decision boundaries during fine-tuning.
The reliability diagram also showed over-confidence in medium-confidence buckets, meaning the model frequently assigned moderate confidence scores even when predictions were incorrect.

## A proposed engineering action
Before deploying this model in production, I would apply temperature scaling on a held-out validation set to improve calibration quality and reduce over-confidence.
I would also implement threshold-based abstention so that predictions below a chosen confidence threshold are routed to human review instead of being automatically accepted.
Finally, I would collect additional balanced training data for underperforming classes and retrain the classifier to reduce the strong class imbalance observed in evaluation.