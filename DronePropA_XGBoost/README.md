# DronePropA — XGBoost add-on experiment

기존 팀의 Random Forest 및 1D-CNN 분석에 **XGBoost**를 추가한 실험 자료입니다. 이 저장소는 원본 센서 `.mat` 비행 자료가 아니라, 팀에서 가공한 `features.csv`(112개 특징, 15,039개 조각)를 이용합니다.

## 결과 요약 (드론 1번, 경로별 5회 홀드아웃)

| 분류 과제 | RF (팀 기존 결과) | XGBoost (추가 학습) | 1D-CNN (팀 기존 결과) | XGBoost Macro-F1 |
|---|---:|---:|---:|---:|
| 정상/손상 (2종) | 90.3% | 89.6% | 97.7% | 0.867 |
| 정상/손상 종류 (4종) | 80.1% | 81.2% | 95.5% | 0.812 |
| 정상/손상 종류·심각도 (10종) | 70.8% | 70.7% | 92.0% | 0.691 |

XGBoost는 트리 150개, 깊이 3, 학습률 0.1을 사용했습니다. 동일한 112개 입력 특징과 경로별 홀드아웃 분할을 적용했으며, 학습·시험 비행 경로는 서로 겹치지 않습니다. 평가는 드론 1번의 비행에서 나온 **13,919개 중첩 구간**으로 계산했습니다. 이 구간들은 서로 독립된 13,919회 비행을 뜻하지 않습니다.

## 모델 파일과 코드

- `train_xgb_team.py`: XGBoost 분류 과제 3가지 학습/교차검증/외부 정상 드론 평가
- `run_fft_ablation.py`: 4분류 문제에서 FFT 특징 추가/제거 효과 평가
- `models/xgb_task1_D1all.json`: 정상 vs 손상 분류 **전체 드론 1번 재학습 모델**
- `models/xgb_task2_D1all.json`: 정상 / F1 / F2 / F3 (4분류) 재학습 모델
- `models/xgb_task3_D1all.json`: 정상 / F1..F3 × SV1..SV3 (10분류) 재학습 모델
- `predict_saved_xgb.py`: JSON 모델을 불러와 다른 드론의 `features.csv`에 적용하는 예제
- `results/*.csv`: 교차검증 점수·예측 결과·특징 중요도·외부 정상 드론 테스트
- `results/protocol.json`: 세부 학습 설정 및 클래스 정의
- `figures/`: Python에서 저장한 평가 이미지
- `plot_xgb_results.m`: MATLAB Online에서 실제 결과 CSV를 읽어 6개 그래프를 그리는 코드
- `features.csv.gz`: 팀에서 추출한 112개 특징 CSV의 gzip 압축본. 데이터셋 출처는 아래 참조

## 설치 및 재현

Python 3.11+ 환경 권장:

```bash
python -m pip install -r requirements.txt
python unpack_features.py
python train_xgb_team.py --features features.csv --output xgb_results --trees 150 --threads 4
python run_fft_ablation.py --features features.csv --output xgb_results
```

저장된 모델을 불러와 드론 2번을 예측하려면:

```bash
python predict_saved_xgb.py --features features.csv --task task2 --drone 2 --out predictions_drone2.csv
```

학습된 JSON 모델은 **드론 1번 전체 데이터로 재학습한 모델**이며 외부 정상 드론 2·3번에 적용하기 위한 것입니다. 경로별 홀드아웃 검증 정확도는 `results/oof_predictions.csv`와 `results/fold_results.csv`를 사용해야 합니다. 전체 데이터 재학습 JSON을 드론 1번에 적용한 결과를 시험 정확도로 쓰면 안 됩니다.

MATLAB에서는 `plot_xgb_results`를 실행합니다. 이 스크립트는 `results/`에 저장한 평가 CSV를 **시각화**할 뿐, XGBoost를 MATLAB에서 학습하지 않습니다.

## 추가 실험 및 한계

4종 분류 XGBoost 정확도: 전체 112개 특징 81.2%, FFT 특징만 81개 78.5%, FFT 제외 31개 68.4%, 모터 제외 108개 80.0%. FFT 특징을 제외하면 12.8%p 감소했습니다.

다른 **정상** 드론 2·3번에 대한 XGBoost 4종 분류의 정상 판정률은 각각 20.4%, 23.0%였습니다. 드론 2·3번에서 **손상 분류 정확도**를 측정한 것은 아닙니다. 다른 드론 일반화에 한계가 있고, 원 데이터 탐색에서 주파수 대역을 선택한 점도 검증 편향 가능성으로 남습니다.

## 데이터 출처

DronePropA, Ismail 외, *Data in Brief* (2025): https://www.sciencedirect.com/science/article/pii/S235234092500321X  
원본 공개 데이터(CC BY 4.0): https://data.mendeley.com/datasets/ftdyxrr3c5/1

팀에서 가공한 `features.csv`는 원본 비행 시계열의 대체물이 아니며, 특징 추출은 팀의 `3_features.py`에서 수행했습니다. 출처를 함께 표기해 주세요.
