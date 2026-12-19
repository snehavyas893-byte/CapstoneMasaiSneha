# Decision records and risk register

## DR-1: Keep prep_time_min and rider_load as features
Context: both could be unknown when the estimate is shown.
Decision: keep them, assuming the kitchen estimate and rider assignment exist at order time.
Consequence: better accuracy, but the live system must supply both values or the estimate degrades.

## DR-2: Serve the logistic regression, not the neural network
Context: the network did not beat the simple model on the test set (see reports/partB_neural_challenger.md).
Decision: serve the logistic regression with a cost-based threshold.
Consequence: readable coefficients and no PyTorch needed at serving time, with a possible small accuracy loss.

## DR-3: Choose the cancel threshold by business cost
Context: a missed cancellation costs INR 120 and a needless contact costs INR 15.
Decision: use the lowest out-of-fold cost threshold instead of 0.5.
Consequence: many more flags and a low precision, which is acceptable only while contacts stay cheap.

## DR-4: No identifiers in prediction logs
Context: logs help monitoring but can leak personal data.
Decision: log only timestamp, model version, endpoint, prediction, confidence and latency.
Consequence: individual predictions cannot be traced to a customer when debugging.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| input drift (new city, monsoon season) | medium | wrong ETAs | PSI checks and the retraining rule |
| low precision causes contact fatigue | high | annoyed customers | keep contacts cheap, review bands |
| small positives per city hide unfairness | medium | unequal treatment | monitor with more data |
| untrusted model file loaded | low | code execution | load only files produced by this repository |
| assistant gives a wrong policy answer | medium | customer harm | similarity threshold, refusal and human escalation |
