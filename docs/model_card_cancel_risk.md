# Model card: cancellation-risk model

## Intended use
Flag orders likely to be cancelled so operations can confirm them proactively. A flag triggers a contact, never an automatic penalty for the customer.

## Training data
9568 cleaned synthetic orders; about 6.5% are cancellations. refund_issued and delivery_time_min are excluded because they are only known after the outcome.

## Metrics (test set)
Precision-recall AUC 0.332 (no-skill 0.066). At threshold 0.10: recall 0.580, precision 0.209, cost INR 5474 per 1,000 orders.

By city (selection rate, true-positive rate, precision):

| city | selection rate | true-positive rate | precision |
|---|---|---|---|
| Bengaluru | 0.189 | 0.515 | 0.173 |
| Delhi | 0.149 | 0.520 | 0.194 |
| Hyderabad | 0.176 | 0.690 | 0.267 |
| Mumbai | 0.225 | 0.655 | 0.161 |
| Pune | 0.165 | 0.537 | 0.282 |

## Limitations
Most flags are false alarms (precision is low), so the action must be cheap. Few real cancellations per city make segment metrics noisy. The data are synthetic.

## Ethical considerations
Do not use the flag to refuse service or to treat a customer worse. Keep personal identifiers out of logs, and review fairness by city regularly.
