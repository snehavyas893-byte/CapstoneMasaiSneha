# Model card: delivery-time (ETA) model

## Intended use
Estimate the delivery time shown to a customer at order time. Not for staff performance reviews or pricing.

## Training data
9568 cleaned synthetic orders (data/train.csv). Features come from `build_features`; prep_time_min and rider_load are assumed known when the estimate is shown.

## Metrics (test set)
RMSE 4.919 min, MAE 3.531 min, R-squared 0.889. See reports/partB_eta_model.md for the baseline comparison and the distance-band table.

By city:

| city | RMSE (min) |
|---|---|
| Bengaluru | 4.617 |
| Delhi | 4.743 |
| Hyderabad | 4.929 |
| Mumbai | 4.811 |
| Pune | 5.479 |

## Limitations
Trained on synthetic data without real traffic, road closures or rider behaviour. Errors grow with distance, so long orders should be shown as a range. Orders with missing distance are the least reliable.

## Ethical considerations
An over-optimistic estimate misleads customers and can unfairly penalise riders. Monitor errors by city and by distance, and retrain when drift is flagged.
