# DronePropA - XGBoost

Propeller damage classification with DronePropA flight data.

## Data

- `features.csv.gz` — 15,039 windows, 112 features
- Drone 1: training and route-based evaluation
- Drone 2/3: normal-flight checks
- 5-fold leave-one-route-out CV

## Model

XGBoost: 150 trees, max depth 3, learning rate 0.1.

| Classification | RF | XGBoost | 1D-CNN |
|---|---:|---:|---:|
| Normal / Damaged | 90.3% | 89.6% | 97.7% |
| Damage type (4 classes) | 80.1% | 81.2% | 95.5% |
| Type + Severity (10 classes) | 70.8% | 70.7% | 92.0% |

## Feature test (4 classes)

| Features | Accuracy |
|---|---:|
| All (112) | 81.2% |
| FFT only (81) | 78.5% |
| No FFT (31) | 68.4% |
| No motor (108) | 80.0% |

Unseen normal drones (4-class model): Drone 2 **20.4%**, Drone 3 **23.0%** predicted as normal.

## Run

```bash
pip install -r requirements.txt
python unpack_features.py
python train_xgb_team.py --features features.csv --output xgb_results --trees 150 --threads 4
python run_fft_ablation.py --features features.csv --output xgb_results
```

`models/`: trained models on all Drone 1 windows.  
`results/`: CV scores and predictions.  
`figures/`: plots.  
`plot_xgb_results.m`: MATLAB plots from result CSVs.

## Source

- [Paper — Ismail et al., Data in Brief (2025)](https://www.sciencedirect.com/science/article/pii/S235234092500321X)
- [DronePropA dataset — CC BY 4.0](https://data.mendeley.com/datasets/ftdyxrr3c5/1)
