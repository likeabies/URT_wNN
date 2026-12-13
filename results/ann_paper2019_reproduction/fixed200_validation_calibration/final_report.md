# Fixed-200 ANN held-out validation calibration: same-test comparison

## 공식 seed 및 범위

- **Official comparison test seed: 20261008.** Old train-based와 new held-out validation 모델을 같은 T별 test array에서 평가했습니다.
- **Additional fresh holdout seed: 20261014.** 기존 결과는 supplementary로 별도 보존했으며 primary comparison에는 포함하지 않았습니다.
- 새 실행은 validation checkpoint 9개의 evaluation-only 평가입니다. 새 학습, calibration, validation search는 하지 않았습니다.
- Test design: rho=1 size 및 rho=.95/.9/.8 power, beta=.9/.6/.3/0, cell당 n=1000; T당 16,000개, 총 48,000개.
- Test fingerprints는 T별로 기존 baseline과 새 평가가 일치합니다: T=50: `d1513a67d48f6f689ceabe1f84c383b7e7518a235529f07c9cc5d119f36230e0`, T=100: `04aaa1699cc91799f9c3ae32421f58a5d679584d24d1d5f3e62d4071046a64aa`, T=250: `e95d95a0efc66894dcde26bd9d9cda1ca2cff288389605f189cf8ac78b1cd7ce`.

## 기존 ANN 실험의 independent-test 사용

| 실험 | Independent test | Seed | 확인된 기록 |
|---|---|---:|---|
| `w2_calibration`, `w2_calibration_t250_extension` | Calibration run은 독립 test 미실행 | 해당 없음 | 각 calibration manifest/run records |
| ANN paper reproduction final test | 완료 | 20261008 | `independent_test/test_manifest.json`, seed별 JSON 9개 |
| 최초 fixed-200 held-out validation 결과 | 완료 | 20261014 | 아래 supplementary로 보존 |
| 이번 same-test validation 모델 비교 | 완료, 9/9 | 20261008 | per-T fingerprint가 old test와 동일 |

## Seed별 independent-test size

Size는 네 null beta의 평균이며 SD는 세 model seed 간 sample SD입니다.

| T | Calibration | Seed 7 | Seed 17 | Seed 27 | Mean | SD | |mean−.05| |
|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | train-based | 0.060750 | 0.060500 | 0.064000 | 0.061750 | 0.001953 | 0.011750 |
| 50 | val-based | 0.053000 | 0.053750 | 0.056250 | 0.054333 | 0.001702 | 0.004333 |
| 100 | train-based | 0.076000 | 0.075250 | 0.089250 | 0.080167 | 0.007875 | 0.030167 |
| 100 | val-based | 0.049500 | 0.052250 | 0.057500 | 0.053083 | 0.004065 | 0.003083 |
| 250 | train-based | 0.078750 | 0.084250 | 0.083250 | 0.082083 | 0.002930 | 0.032083 |
| 250 | val-based | 0.046500 | 0.049250 | 0.057000 | 0.050917 | 0.005445 | 0.000917 |

| T | Old size | New size | Old error | New error | Improvement |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.061750 | 0.054333 | 0.011750 | 0.004333 | 0.007417 |
| 100 | 0.080167 | 0.053083 | 0.030167 | 0.003083 | 0.027083 |
| 250 | 0.082083 | 0.050917 | 0.032083 | 0.000917 | 0.031167 |

## Beta별 size (%)

| T | beta | Old | New | New − old |
|---:|---:|---:|---:|---:|
| 50 | 0.9 | 3.367 | 2.800 | -0.567pp |
| 50 | 0.6 | 4.567 | 4.133 | -0.433pp |
| 50 | 0.3 | 5.767 | 4.867 | -0.900pp |
| 50 | 0.0 | 11.000 | 9.933 | -1.067pp |
| 100 | 0.9 | 5.333 | 3.333 | -2.000pp |
| 100 | 0.6 | 6.600 | 4.200 | -2.400pp |
| 100 | 0.3 | 8.067 | 5.533 | -2.533pp |
| 100 | 0.0 | 12.067 | 8.167 | -3.900pp |
| 250 | 0.9 | 7.700 | 5.000 | -2.700pp |
| 250 | 0.6 | 7.000 | 4.700 | -2.300pp |
| 250 | 0.3 | 8.800 | 5.300 | -3.500pp |
| 250 | 0.0 | 9.333 | 5.367 | -3.967pp |

## Power by rho (%)

| T | rho | Old | New | New − old | Paper |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.95 | 16.542 | 14.583 | -1.958pp | 14.225 |
| 50 | 0.90 | 29.592 | 26.758 | -2.833pp | 25.400 |
| 50 | 0.80 | 59.117 | 55.183 | -3.933pp | 46.575 |
| 100 | 0.95 | 38.392 | 28.075 | -10.317pp | 27.725 |
| 100 | 0.90 | 71.208 | 58.475 | -12.733pp | 56.350 |
| 100 | 0.80 | 95.158 | 90.650 | -4.508pp | 85.200 |
| 250 | 0.95 | 82.408 | 69.242 | -13.167pp | 66.000 |
| 250 | 0.90 | 98.392 | 95.742 | -2.650pp | 92.625 |
| 250 | 0.80 | 99.958 | 99.708 | -0.250pp | 99.200 |

## 최종 요약

| T | Old w2 | New w2 | Old size ± SD | New size ± SD | Old power ± SD | New power ± SD | Paper size | Paper power |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.375 | 0.345 | 0.061750 ± 0.001953 | 0.054333 ± 0.001702 | 0.350833 ± 0.012924 | 0.321750 ± 0.008023 | 0.061750 | 0.287333 |
| 100 | 0.4375 | 0.3 | 0.080167 ± 0.007875 | 0.053083 ± 0.004065 | 0.682528 ± 0.018379 | 0.590667 ± 0.019640 | 0.059000 | 0.564250 |
| 250 | 0.6375 | 0.31 | 0.082083 ± 0.002930 | 0.050917 ± 0.005445 | 0.935861 ± 0.003502 | 0.882306 ± 0.003174 | 0.055250 | 0.859417 |

## Paper numerical agreement

| T | Metric | Old MAD (pp) | New MAD (pp) |
|---:|---|---:|---:|
| 50 | size | 0.783 | 0.808 |
| 50 | power | 6.350 | 3.619 |
| 100 | size | 2.200 | 1.442 |
| 100 | power | 11.828 | 3.436 |
| 250 | size | 2.683 | 0.483 |
| 250 | power | 7.644 | 2.361 |

## 해석

- **Size 근접성:** 동일 test 배열에서 val-based 절대 오차 개선은 T=50/100/250 각각 0.742/2.708/3.117pp입니다.
- **Seed SD:** T=50 0.195→0.170pp, T=100 0.788→0.406pp로 감소했고 T=250 0.293→0.544pp로 증가했습니다.
- **Seed별:** T=50/100/250 모두 seed 7/17/27 각각에서 size가 낮아졌습니다. T=50은 6개 비교 중 가장 작은 개선 폭도 0.775pp였습니다.
- **Beta=0:** new−old size 변화는 T=50/100/250에서 −1.067/−3.900/−3.967pp로, 세 T 모두 낮아졌습니다.
- **Power:** 12개 power cell 평균의 new−old 변화는 T=50/100/250에서 -2.908/-9.186/-5.356pp입니다.
- **Paper agreement:** size MAD는 T=50에서 0.783→0.808pp로 약간 악화됐고 T=100에서 2.200→1.442pp, T=250에서 2.683→0.483pp로 개선됐습니다. Power MAD는 세 T 모두 낮아졌습니다: 6.350→3.619pp, 11.828→3.436pp, 7.644→2.361pp.

## 보존 및 provenance

20261014 결과는 `additional_holdout_testseed20261014/` 및 `*_testseed20261014.*` 사본으로 보존했습니다. Primary CSV/summary/report는 20261008을 기준으로 합니다.
Official run JSON, cell-level 결과, fingerprint, checkpoint hash와 W&B run ID는 `test_seed_20261008/`에 있습니다.
