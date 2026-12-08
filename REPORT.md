

\# StationWatch — Operational Handover



\*\*Author:\*\* Vedant Sharma  

\*\*Course:\*\* AIGC 5005 — Lab 10



\## Deployment



StationWatch estimates the probability that a bike-share

station will run out of bicycles within the next hour.

The shipped version, v0002, uses standardized logistic

regression with C=0.01 and a warning threshold of 0.50.



Start the application from the repository root using

Windows Command Prompt:



```cmd

set MODEL\_ROOT=registry

set MODEL\_VERSION=v0002

python -m stationwatch.serve

```



\## Model selection



I selected average precision because approximately 25% of

records represent empty-station events. The majority-label

baseline achieved 74.83% validation accuracy but detected

no positive events, producing average precision of 0.251667.



Six candidate configurations were compared using validation

data only. Logistic regression with C=0.01 achieved average

precision of 0.779955. The three logistic configurations

were effectively tied within the predefined tolerance of

0.005. Stronger regularization broke the tie.



The best forest achieved 0.772404, so the observed

difference does not establish that logistic regression is

generally superior.



\## Performance



Across seeds 42, 123 and 2026, the selected configuration

achieved mean validation average precision of 0.765763,

ranging from 0.749214 to 0.779955, a spread of 0.030741.



The fixed held-out test partition was evaluated once,

after model selection. Test average precision was 0.785842,

ROC-AUC was 0.906267, accuracy was 84.58%, precision was

80.31%, recall was 51.32%, and F1 was 0.626263.



Accuracy hides an important operational weakness: the model

missed 147 of 302 empty-station events and generated 38

false alarms. Nearly half of actual shortages were missed

at the configured threshold.



\## Traceability and reproduction



Settings, training fingerprints, library versions and

model hashes are recorded in registry/v0002/metadata.json.

Experiment results and final scores are preserved in

reports/results.csv and reports/final.json.



Reproduce the validation reports using:



```bash

python -m stationwatch.cli sweep --config configs/base.yaml

```



The sweep does not repeat the final test evaluation.



\## Operational limitations



The application passed local deployment checks and 142

automated tests. However, its training data is synthetic,

and real-world probability calibration remains unverified.



Unseen stations, seasonal changes, live data integration,

concurrent users and production security were not tested.



Operations staff should use warnings alongside station

monitoring and human judgement. A low predicted probability

does not guarantee bicycle availability. Further real-world

validation and threshold assessment are necessary before

automated redistribution decisions.



