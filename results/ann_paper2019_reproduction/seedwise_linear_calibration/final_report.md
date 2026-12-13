# ANN seed-wise linear calibration

18개 모델을 model seed별로 독립 보정하고 처음부터 재학습했습니다. Test 결과는 calibration이나 선택에 사용하지 않았습니다.

## 개별 모델 결과

| T | seed | method | w2* | R² | train size | validation size | independent test size | mean power |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 7 | train | 0.37848814 | 0.99423 | 4.748% | 5.682% | 6.100% | 33.892% |
| 50 | 7 | validation | 0.34438017 | 1.00000 | 4.102% | 4.952% | 5.225% | 31.375% |
| 50 | 17 | train | 0.36482062 | 0.99089 | 4.793% | 5.598% | 6.125% | 34.150% |
| 50 | 17 | validation | 0.33689708 | 1.00000 | 4.217% | 5.040% | 5.350% | 31.667% |
| 50 | 27 | train | 0.36370895 | 0.99485 | 4.925% | 5.812% | 6.050% | 35.258% |
| 50 | 27 | validation | 0.33380282 | 1.00000 | 4.077% | 4.913% | 5.100% | 31.992% |
| 100 | 7 | train | 0.45767240 | 0.99732 | 4.955% | 7.298% | 7.475% | 67.575% |
| 100 | 7 | validation | 0.32012505 | 0.99871 | 2.803% | 4.933% | 5.425% | 59.475% |
| 100 | 17 | train | 0.46199443 | 0.99818 | 4.857% | 7.297% | 7.650% | 67.658% |
| 100 | 17 | validation | 0.32766114 | 0.99959 | 2.973% | 5.162% | 5.775% | 60.825% |
| 100 | 27 | train | 0.39145663 | 0.99652 | 5.045% | 7.570% | 8.525% | 67.808% |
| 100 | 27 | validation | 0.27081512 | 0.99949 | 2.872% | 5.075% | 5.400% | 60.033% |
| 250 | 7 | train | 0.66158113 | 0.99617 | 5.213% | 8.573% | 8.150% | 93.883% |
| 250 | 7 | validation | 0.33479034 | 0.99991 | 1.685% | 4.823% | 4.775% | 88.083% |
| 250 | 17 | train | 0.61597774 | 0.99381 | 4.942% | 8.592% | 8.325% | 93.517% |
| 250 | 17 | validation | 0.30987224 | 0.99938 | 1.710% | 4.960% | 5.100% | 88.408% |
| 250 | 27 | train | 0.59440461 | 0.99411 | 4.847% | 8.287% | 7.900% | 93.492% |
| 250 | 27 | validation | 0.29085911 | 0.99998 | 1.640% | 5.065% | 5.400% | 88.475% |

## 기존 grid 결과와 비교

| T | seed | method | grid w2 | linear w2* | grid test size | linear test size | grid power | linear power |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 7 | train vs train_grid | 0.375000 | 0.37848814 | 6.075% | 6.100% | 33.817% | 33.892% |
| 50 | 7 | train vs validation_grid | 0.345000 | 0.37848814 | 5.300% | 6.100% | 31.292% | 33.892% |
| 50 | 7 | validation vs train_grid | 0.375000 | 0.34438017 | 6.075% | 5.225% | 33.817% | 31.375% |
| 50 | 7 | validation vs validation_grid | 0.345000 | 0.34438017 | 5.300% | 5.225% | 31.292% | 31.375% |
| 50 | 17 | train vs train_grid | 0.375000 | 0.36482062 | 6.050% | 6.125% | 35.033% | 34.150% |
| 50 | 17 | train vs validation_grid | 0.345000 | 0.36482062 | 5.375% | 6.125% | 32.375% | 34.150% |
| 50 | 17 | validation vs train_grid | 0.375000 | 0.33689708 | 6.050% | 5.350% | 35.033% | 31.667% |
| 50 | 17 | validation vs validation_grid | 0.345000 | 0.33689708 | 5.375% | 5.350% | 32.375% | 31.667% |
| 50 | 27 | train vs train_grid | 0.375000 | 0.36370895 | 6.400% | 6.050% | 36.400% | 35.258% |
| 50 | 27 | train vs validation_grid | 0.345000 | 0.36370895 | 5.625% | 6.050% | 32.858% | 35.258% |
| 50 | 27 | validation vs train_grid | 0.375000 | 0.33380282 | 6.400% | 5.100% | 36.400% | 31.992% |
| 50 | 27 | validation vs validation_grid | 0.345000 | 0.33380282 | 5.625% | 5.100% | 32.858% | 31.992% |
| 100 | 7 | train vs train_grid | 0.437500 | 0.45767240 | 7.600% | 7.475% | 67.192% | 67.575% |
| 100 | 7 | train vs validation_grid | 0.300000 | 0.45767240 | 4.950% | 7.475% | 58.117% | 67.575% |
| 100 | 7 | validation vs train_grid | 0.437500 | 0.32012505 | 7.600% | 5.425% | 67.192% | 59.475% |
| 100 | 7 | validation vs validation_grid | 0.300000 | 0.32012505 | 4.950% | 5.425% | 58.117% | 59.475% |
| 100 | 17 | train vs train_grid | 0.437500 | 0.46199443 | 7.525% | 7.650% | 67.192% | 67.658% |
| 100 | 17 | train vs validation_grid | 0.300000 | 0.46199443 | 5.225% | 7.650% | 57.758% | 67.658% |
| 100 | 17 | validation vs train_grid | 0.437500 | 0.32766114 | 7.525% | 5.775% | 67.192% | 60.825% |
| 100 | 17 | validation vs validation_grid | 0.300000 | 0.32766114 | 5.225% | 5.775% | 57.758% | 60.825% |
| 100 | 27 | train vs train_grid | 0.437500 | 0.39145663 | 8.925% | 8.525% | 70.375% | 67.808% |
| 100 | 27 | train vs validation_grid | 0.300000 | 0.39145663 | 5.750% | 8.525% | 61.325% | 67.808% |
| 100 | 27 | validation vs train_grid | 0.437500 | 0.27081512 | 8.925% | 5.400% | 70.375% | 60.033% |
| 100 | 27 | validation vs validation_grid | 0.300000 | 0.27081512 | 5.750% | 5.400% | 61.325% | 60.033% |
| 250 | 7 | train vs train_grid | 0.637500 | 0.66158113 | 7.875% | 8.150% | 93.200% | 93.883% |
| 250 | 7 | train vs validation_grid | 0.310000 | 0.66158113 | 4.650% | 8.150% | 87.950% | 93.883% |
| 250 | 7 | validation vs train_grid | 0.637500 | 0.33479034 | 7.875% | 4.775% | 93.200% | 88.083% |
| 250 | 7 | validation vs validation_grid | 0.310000 | 0.33479034 | 4.650% | 4.775% | 87.950% | 88.083% |
| 250 | 17 | train vs train_grid | 0.637500 | 0.61597774 | 8.425% | 8.325% | 93.675% | 93.517% |
| 250 | 17 | train vs validation_grid | 0.310000 | 0.61597774 | 4.925% | 8.325% | 88.167% | 93.517% |
| 250 | 17 | validation vs train_grid | 0.637500 | 0.30987224 | 8.425% | 5.100% | 93.675% | 88.408% |
| 250 | 17 | validation vs validation_grid | 0.310000 | 0.30987224 | 4.925% | 5.100% | 88.167% | 88.408% |
| 250 | 27 | train vs train_grid | 0.637500 | 0.59440461 | 8.325% | 7.900% | 93.883% | 93.492% |
| 250 | 27 | train vs validation_grid | 0.310000 | 0.59440461 | 5.700% | 7.900% | 88.575% | 93.492% |
| 250 | 27 | validation vs train_grid | 0.637500 | 0.29085911 | 8.325% | 5.400% | 93.883% | 88.475% |
| 250 | 27 | validation vs validation_grid | 0.310000 | 0.29085911 | 5.700% | 5.400% | 88.575% | 88.475% |

## Seed별 평균과 SD

각 T 및 calibration method 안에서 seed 7/17/27의 평균과 sample SD (ddof=1)입니다. Calibration에는 seed 평균을 사용하지 않았습니다.

| T | method | metric | mean | sample SD |
|---:|---|---|---:|---:|
| 50 | train | w2 | 0.36900590 | 0.00823064 |
| 50 | train | train_size | 0.04822222 | 0.00091808 |
| 50 | train | validation_size | 0.05697222 | 0.00107514 |
| 50 | train | independent_test_size | 0.06091667 | 0.00038188 |
| 50 | train | mean_power | 0.34433333 | 0.00726053 |
| 50 | validation | w2 | 0.33836002 | 0.00543831 |
| 50 | validation | train_size | 0.04131667 | 0.00074666 |
| 50 | validation | validation_size | 0.04968333 | 0.00064957 |
| 50 | validation | independent_test_size | 0.05225000 | 0.00125000 |
| 50 | validation | mean_power | 0.31677778 | 0.00308483 |
| 100 | train | w2 | 0.43704115 | 0.03953646 |
| 100 | train | train_size | 0.04952222 | 0.00094197 |
| 100 | train | validation_size | 0.07388333 | 0.00157330 |
| 100 | train | independent_test_size | 0.07883333 | 0.00562546 |
| 100 | train | mean_power | 0.67680556 | 0.00118243 |
| 100 | validation | w2 | 0.30620044 | 0.03087538 |
| 100 | validation | train_size | 0.02882778 | 0.00085543 |
| 100 | validation | validation_size | 0.05056667 | 0.00115265 |
| 100 | validation | independent_test_size | 0.05533333 | 0.00209662 |
| 100 | validation | mean_power | 0.60111111 | 0.00678352 |
| 250 | train | w2 | 0.62398783 | 0.03429712 |
| 250 | train | train_size | 0.05000556 | 0.00190295 |
| 250 | train | validation_size | 0.08483889 | 0.00171045 |
| 250 | train | independent_test_size | 0.08125000 | 0.00213600 |
| 250 | train | mean_power | 0.93630556 | 0.00219269 |
| 250 | validation | w2 | 0.31184056 | 0.02203166 |
| 250 | validation | train_size | 0.01678333 | 0.00035473 |
| 250 | validation | validation_size | 0.04949444 | 0.00121179 |
| 250 | validation | independent_test_size | 0.05091667 | 0.00312583 |
| 250 | validation | mean_power | 0.88322222 | 0.00209552 |

## Dataset fingerprints

| T | seed |
|---:|---|
| 50 | `d1513a67d48f6f689ceabe1f84c383b7e7518a235529f07c9cc5d119f36230e0` |
| 100 | `04aaa1699cc91799f9c3ae32421f58a5d679584d24d1d5f3e62d4071046a64aa` |
| 250 | `e95d95a0efc66894dcde26bd9d9cda1ca2cff288389605f189cf8ac78b1cd7ce` |

Official saved final-test fingerprint was used as the reference. The T=50 hash typed in the request differs from the saved official manifest; the saved manifest and all prior official evaluation files agree on the hash shown above.
