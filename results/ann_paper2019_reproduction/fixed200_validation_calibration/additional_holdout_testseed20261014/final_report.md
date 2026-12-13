# Fixed-200 ANN held-out calibration supplementary experiment

기존 primary reproduction 결과를 보존하고, 독립 null validation 평균만으로 w2를 선택한 후 새 test stream으로 평가했습니다. Epoch/optimizer/model/loss는 고정했습니다.

Training seed=20191007, validation seed=20261013, old test seed=20261008, new test seed=20261014. Validation은 T별 12 beta × 5000=60000 null series. Test는 T별 16 cells × 1000=16000 series, 총 48000개이며 model seeds 7/17/27이 공유합니다.

## Calibration

| T | initial endpoints | final bracket | fine grid | selected w2 | validation mean ± SD | old w2 difference |
|---|---|---|---|---|---|---|
| 50 | [0.32, 0.37] | [0.32, 0.37] | [0.32, 0.3325, 0.345, 0.3575, 0.37] | 0.345 | 0.050767 ± 0.000855 | -0.030000 |
| 100 | [0.32, 0.4] | [0.24, 0.32] | [0.24, 0.26, 0.28, 0.3, 0.32] | 0.3 | 0.049094 ± 0.005119 | -0.137500 |
| 250 | [0.4, 0.52] | [0.28, 0.4] | [0.28, 0.31, 0.34, 0.37, 0.4] | 0.31 | 0.050311 ± 0.001842 | -0.327500 |

## Endpoint 및 adaptive 경로

- {"T": 50, "current_interval": [0.32, 0.37], "endpoint_sizes": [0.04605, 0.05697222222222222], "action": "fine", "interval": [0.32, 0.37]}
- {"T": 100, "current_interval": [0.32, 0.4], "endpoint_sizes": [0.052866666666666666, 0.06767222222222222], "action": "extend", "w2": 0.24, "interval": [0.24, 0.32], "observed_slope": 0.18506944444444434}
- {"T": 100, "current_interval": [0.24, 0.32], "endpoint_sizes": [0.03821666666666667, 0.052866666666666666], "action": "fine", "interval": [0.24, 0.32]}
- {"T": 250, "current_interval": [0.4, 0.52], "endpoint_sizes": [0.06017222222222222, 0.0744888888888889], "action": "extend", "w2": 0.28, "interval": [0.28, 0.4], "observed_slope": 0.11930555555555566}
- {"T": 250, "current_interval": [0.28, 0.4], "endpoint_sizes": [0.04647777777777778, 0.06017222222222222], "action": "fine", "interval": [0.28, 0.4]}

## Primary size comparison

| T | old train w2 | old train size | old test size | new w2 | validation size | new test size | paper size | old gap | new gap |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 0.375000 | 0.050006 | 0.061750 | 0.345000 | 0.050767 | 0.059000 | 0.061750 | 0.011750 | 0.009000 |
| 100 | 0.437500 | 0.051411 | 0.080167 | 0.300000 | 0.049094 | 0.058833 | 0.059000 | 0.030167 | 0.008833 |
| 250 | 0.637500 | 0.050072 | 0.082083 | 0.310000 | 0.050311 | 0.050917 | 0.055250 | 0.032083 | 0.000917 |

## Power comparison (rates)

| T | rho | old | new | paper |
|---|---|---|---|---|
| 50 | 0.95 | 0.165417 | 0.145333 | 0.142250 |
| 50 | 0.9 | 0.295917 | 0.271667 | 0.254000 |
| 50 | 0.8 | 0.591167 | 0.542417 | 0.465750 |
| 100 | 0.95 | 0.383917 | 0.285500 | 0.277250 |
| 100 | 0.9 | 0.712083 | 0.592083 | 0.563500 |
| 100 | 0.8 | 0.951583 | 0.903083 | 0.852000 |
| 250 | 0.95 | 0.824083 | 0.698417 | 0.660000 |
| 250 | 0.9 | 0.983917 | 0.955167 | 0.926250 |
| 250 | 0.8 | 0.999583 | 0.996917 | 0.992000 |

## 해석

새 test에서 0.05까지의 절대 거리가 줄어든 T: 3/3. Size 감소에 동반된 power 감소는 단독으로 실패를 의미하지 않습니다.

Case 1은 validation과 test 모두 약 5%로 유지되는 경우, Case 2는 validation은 근접하지만 test에서 상승하는 경우, Case 3은 validation 단계부터 seed/beta 변동이 큰 경우입니다. 고정된 formal cutoff 없이 mean/SD와 beta별 결과를 함께 검토해야 합니다.

Calibration averages 12 beta values, final size averages 4. Matched 4-beta validation size is reported.
Old and new independent datasets use different random streams; this is an unpaired descriptive comparison.
Model-seed SD on shared samples is not uncertainty across independent datasets; one data seed is used.

신규 학습 42개, 역사적 checkpoint 재사용 9개. Fine endpoints와 최종 선택 checkpoint는 재학습하지 않았습니다.

실행 시간(artifact 업로드 전): 5.814시간. 실행 main SHA: `dd29258a2c3d6baa2d9a3b9c15c1a979298c6ab9`.
