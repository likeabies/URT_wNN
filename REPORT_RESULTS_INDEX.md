# Report results index

보고서 탐색용 인덱스. 로컬 `results/`의 작은 요약·설정과 기존 GitHub main의 코드·그림을 포함한다. 대용량 원본, checkpoint, batch 진단은 이번 커밋에 추가하지 않았다. Status는 저장된 메타데이터를 기준으로 하며, 결과 파일 존재만으로 완료를 추정하지 않는다.

## Code and configuration

- Source: [src/](src/), [configs/](configs/), [scripts/](scripts/)
- CPU PyTorch LSTM: [lstm_cpu_pytorch_runtime_20261125/](lstm_cpu_pytorch_runtime_20261125/)
- Safe Adam CPU scripts: [experiment_archive_20261213/safe_adam_cpu_scripts/](experiment_archive_20261213/safe_adam_cpu_scripts/)

## Fixed-length ANN reproduction

- Result directory: [results/ann_paper2019_reproduction](results/ann_paper2019_reproduction)
- Important result files: [results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report.md](results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report.md); [results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report_testseed20261014.md](results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report_testseed20261014.md); [results/ann_paper2019_reproduction/seedwise_linear_calibration/final_report.md](results/ann_paper2019_reproduction/seedwise_linear_calibration/final_report.md); [results/ann_paper2019_reproduction/fixed200_validation_calibration/additional_holdout_testseed20261014/final_report.md](results/ann_paper2019_reproduction/fixed200_validation_calibration/additional_holdout_testseed20261014/final_report.md); [results/ann_paper2019_reproduction/independent_test/final_reproduction_report.md](results/ann_paper2019_reproduction/independent_test/final_reproduction_report.md); [results/ann_paper2019_reproduction/independent_test/final_reproduction_summary.json](results/ann_paper2019_reproduction/independent_test/final_reproduction_summary.json); [results/ann_paper2019_reproduction/fixed200_validation_calibration/beta_size_comparison_testseed20261008.csv](results/ann_paper2019_reproduction/fixed200_validation_calibration/beta_size_comparison_testseed20261008.csv)
- Important figure files: 없음
- Status: saved_results; independent-test receipt verified
- Purpose: Fixed-length ANN 재현, w2 calibration 및 independent test 비교.

## ANN independent_test

- Result directory: [results/ann_paper2019_reproduction/independent_test](results/ann_paper2019_reproduction/independent_test)
- Important result files: [results/ann_paper2019_reproduction/independent_test/final_reproduction_report.md](results/ann_paper2019_reproduction/independent_test/final_reproduction_report.md); [results/ann_paper2019_reproduction/independent_test/final_reproduction_summary.json](results/ann_paper2019_reproduction/independent_test/final_reproduction_summary.json); [results/ann_paper2019_reproduction/independent_test/paper_comparison.csv](results/ann_paper2019_reproduction/independent_test/paper_comparison.csv); [results/ann_paper2019_reproduction/independent_test/protocol_comparison.json](results/ann_paper2019_reproduction/independent_test/protocol_comparison.json); [results/ann_paper2019_reproduction/independent_test/summary_by_T.json](results/ann_paper2019_reproduction/independent_test/summary_by_T.json); [results/ann_paper2019_reproduction/independent_test/evaluation_T100_seed17.json](results/ann_paper2019_reproduction/independent_test/evaluation_T100_seed17.json); [results/ann_paper2019_reproduction/independent_test/evaluation_T100_seed27.json](results/ann_paper2019_reproduction/independent_test/evaluation_T100_seed27.json)
- Important figure files: 없음
- Status: saved_results; see manifests
- Purpose: ANN 평가 및 calibration 결과 탐색.

## ANN w2_calibration_t250_extension

- Result directory: [results/ann_paper2019_reproduction/w2_calibration_t250_extension](results/ann_paper2019_reproduction/w2_calibration_t250_extension)
- Important result files: [results/ann_paper2019_reproduction/w2_calibration_t250_extension/extension_coarse_summary.csv](results/ann_paper2019_reproduction/w2_calibration_t250_extension/extension_coarse_summary.csv); [results/ann_paper2019_reproduction/w2_calibration_t250_extension/extension_fine_summary.csv](results/ann_paper2019_reproduction/w2_calibration_t250_extension/extension_fine_summary.csv); [results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.65_ms-17_lr-0.001_bs-256/summary.json](results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.65_ms-17_lr-0.001_bs-256/summary.json); [results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.65_ms-27_lr-0.001_bs-256/summary.json](results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.65_ms-27_lr-0.001_bs-256/summary.json); [results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.65_ms-7_lr-0.001_bs-256/summary.json](results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.65_ms-7_lr-0.001_bs-256/summary.json); [results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.6_ms-17_lr-0.001_bs-256/summary.json](results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.6_ms-17_lr-0.001_bs-256/summary.json); [results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.6_ms-27_lr-0.001_bs-256/summary.json](results/ann_paper2019_reproduction/w2_calibration_t250_extension/ann_paper2019_reproduction_w2_calibration_t250_extension_extension_coarse_T250_w2-0.6_ms-27_lr-0.001_bs-256/summary.json)
- Important figure files: 없음
- Status: saved_results; see manifests
- Purpose: ANN 평가 및 calibration 결과 탐색.

## ANN fixed200_validation_calibration

- Result directory: [results/ann_paper2019_reproduction/fixed200_validation_calibration](results/ann_paper2019_reproduction/fixed200_validation_calibration)
- Important result files: [results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report.md](results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report.md); [results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report_testseed20261014.md](results/ann_paper2019_reproduction/fixed200_validation_calibration/final_report_testseed20261014.md); [results/ann_paper2019_reproduction/fixed200_validation_calibration/additional_holdout_testseed20261014/final_report.md](results/ann_paper2019_reproduction/fixed200_validation_calibration/additional_holdout_testseed20261014/final_report.md); [results/ann_paper2019_reproduction/fixed200_validation_calibration/beta_size_comparison_testseed20261008.csv](results/ann_paper2019_reproduction/fixed200_validation_calibration/beta_size_comparison_testseed20261008.csv); [results/ann_paper2019_reproduction/fixed200_validation_calibration/paper_comparison.csv](results/ann_paper2019_reproduction/fixed200_validation_calibration/paper_comparison.csv); [results/ann_paper2019_reproduction/fixed200_validation_calibration/paper_comparison_testseed20261014.csv](results/ann_paper2019_reproduction/fixed200_validation_calibration/paper_comparison_testseed20261014.csv); [results/ann_paper2019_reproduction/fixed200_validation_calibration/power_comparison.csv](results/ann_paper2019_reproduction/fixed200_validation_calibration/power_comparison.csv)
- Important figure files: 없음
- Status: saved_results; see manifests
- Purpose: ANN 평가 및 calibration 결과 탐색.

## Fixed-length RNN CPU

- Result directory: [results/rnn_paper2019_fixed200_cpu_20261021](results/rnn_paper2019_fixed200_cpu_20261021)
- Important result files: [results/rnn_paper2019_fixed200_cpu_20261021/final_report.md](results/rnn_paper2019_fixed200_cpu_20261021/final_report.md); [results/rnn_paper2019_fixed200_cpu_20261021/model_comparison.csv](results/rnn_paper2019_fixed200_cpu_20261021/model_comparison.csv); [results/rnn_paper2019_fixed200_cpu_20261021/reference_comparison.json](results/rnn_paper2019_fixed200_cpu_20261021/reference_comparison.json); [results/rnn_paper2019_fixed200_cpu_20261021/completion_summary.json](results/rnn_paper2019_fixed200_cpu_20261021/completion_summary.json); [results/rnn_paper2019_fixed200_cpu_20261021/training_grid/point_summary.csv](results/rnn_paper2019_fixed200_cpu_20261021/training_grid/point_summary.csv); [results/rnn_paper2019_fixed200_cpu_20261021/validation_grid/point_summary.csv](results/rnn_paper2019_fixed200_cpu_20261021/validation_grid/point_summary.csv); [results/rnn_paper2019_fixed200_cpu_20261021/fits/grid_T100_seed17_131c88e51ddafbed/summary.json](results/rnn_paper2019_fixed200_cpu_20261021/fits/grid_T100_seed17_131c88e51ddafbed/summary.json)
- Important figure files: 없음
- Status: saved_results; see completion_summary.json
- Purpose: ANN/LSTM 대비 RNN 성능 및 calibration 비교.

## RNN training grid continuation

- Result directory: [results/rnn_training_grid_continuation_20261027](results/rnn_training_grid_continuation_20261027)
- Important result files: [results/rnn_training_grid_continuation_20261027/report.md](results/rnn_training_grid_continuation_20261027/report.md); [results/rnn_training_grid_continuation_20261027/summary.csv](results/rnn_training_grid_continuation_20261027/summary.csv); [results/rnn_training_grid_continuation_20261027/run_manifest.json](results/rnn_training_grid_continuation_20261027/run_manifest.json); [results/rnn_training_grid_continuation_20261027/protocol.json](results/rnn_training_grid_continuation_20261027/protocol.json); [results/rnn_training_grid_continuation_20261027/diagnostics.json](results/rnn_training_grid_continuation_20261027/diagnostics.json); [results/rnn_training_grid_continuation_20261027/metrics_by_seed.csv](results/rnn_training_grid_continuation_20261027/metrics_by_seed.csv); [results/rnn_training_grid_continuation_20261027/fits/grid_T100_seed17_131c88e51ddafbed/metrics_200.json](results/rnn_training_grid_continuation_20261027/fits/grid_T100_seed17_131c88e51ddafbed/metrics_200.json)
- Important figure files: 없음
- Status: complete
- Purpose: RNN 학습 grid 후속 조건 비교.

## Ordered shared-length RNN 16 conditions

- Result directory: [results/rnn_shared_length_20261029](results/rnn_shared_length_20261029)
- Important result files: [results/rnn_shared_length_20261029/summary.json](results/rnn_shared_length_20261029/summary.json); [results/rnn_shared_length_20261029/protocol.attempt_O01_ASC.json](results/rnn_shared_length_20261029/protocol.attempt_O01_ASC.json); [results/rnn_shared_length_20261029/protocol.json](results/rnn_shared_length_20261029/protocol.json); [results/rnn_shared_length_20261029/protocol.pre_ordered16.json](results/rnn_shared_length_20261029/protocol.pre_ordered16.json); [results/rnn_shared_length_20261029/O01_ASC_w020_bs256/config.json](results/rnn_shared_length_20261029/O01_ASC_w020_bs256/config.json); [results/rnn_shared_length_20261029/O01_DESC_w020_bs256/config.json](results/rnn_shared_length_20261029/O01_DESC_w020_bs256/config.json); [results/rnn_shared_length_20261029/O02_ASC_w030_bs256/config.json](results/rnn_shared_length_20261029/O02_ASC_w030_bs256/config.json)
- Important figure files: 없음
- Status: all_done (queue_state.json; per-condition outcomes in summary.json)
- Purpose: ASC/DESC exact-length 순서에 따른 RNN 안정성 비교.

## Variable-length CPU LSTM — Safe Adam

- Result directory: [results/lstm_variable_length_cpu_20261125](results/lstm_variable_length_cpu_20261125)
- Important result files: [results/lstm_variable_length_cpu_20261125/R01/run_manifest.json](results/lstm_variable_length_cpu_20261125/R01/run_manifest.json); [results/lstm_variable_length_cpu_20261125/protocol.json](results/lstm_variable_length_cpu_20261125/protocol.json); [results/lstm_variable_length_cpu_20261125/ordered_config.json](results/lstm_variable_length_cpu_20261125/ordered_config.json); [results/lstm_variable_length_cpu_20261125/random_config.json](results/lstm_variable_length_cpu_20261125/random_config.json); [results/lstm_variable_length_cpu_20261125/queue_state.json](results/lstm_variable_length_cpu_20261125/queue_state.json); [results/lstm_variable_length_cpu_20261125/R01_exit.json](results/lstm_variable_length_cpu_20261125/R01_exit.json); [results/lstm_variable_length_cpu_20261125/conditions.json](results/lstm_variable_length_cpu_20261125/conditions.json)
- Important figure files: 없음
- Status: blocked; manual_stop_20261125.json
- Purpose: MPS 대비 CPU 수치 안정성 확인; 사용자 요청으로 중단된 이전 실행.

## Variable-length CPU LSTM — PyTorch Adam

- Result directory: [results/lstm_variable_length_cpu_pytorch_20261125](results/lstm_variable_length_cpu_pytorch_20261125)
- Important result files: [results/lstm_variable_length_cpu_pytorch_20261125/summary.json](results/lstm_variable_length_cpu_pytorch_20261125/summary.json); [results/lstm_variable_length_cpu_pytorch_20261125/R01/run_manifest.json](results/lstm_variable_length_cpu_pytorch_20261125/R01/run_manifest.json); [results/lstm_variable_length_cpu_pytorch_20261125/protocol.json](results/lstm_variable_length_cpu_pytorch_20261125/protocol.json); [results/lstm_variable_length_cpu_pytorch_20261125/ordered_config.json](results/lstm_variable_length_cpu_pytorch_20261125/ordered_config.json); [results/lstm_variable_length_cpu_pytorch_20261125/random_config.json](results/lstm_variable_length_cpu_pytorch_20261125/random_config.json); [results/lstm_variable_length_cpu_pytorch_20261125/queue_state.json](results/lstm_variable_length_cpu_pytorch_20261125/queue_state.json); [results/lstm_variable_length_cpu_pytorch_20261125/R01_exit.json](results/lstm_variable_length_cpu_pytorch_20261125/R01_exit.json)
- Important figure files: 없음
- Status: done (summary.json; completion policy may stop early)
- Purpose: 표준 PyTorch Adam CPU LSTM의 Random-T/Ordered-T 큐.

## Length recovery T50 to T100

- Result directory: [results/length_recovery_T50_to_T100_20261120](results/length_recovery_T50_to_T100_20261120)
- Important result files: [results/length_recovery_T50_to_T100_20261120/run_manifest.json](results/length_recovery_T50_to_T100_20261120/run_manifest.json); [results/length_recovery_T50_to_T100_20261120/completion/run_manifest.json](results/length_recovery_T50_to_T100_20261120/completion/run_manifest.json); [results/length_recovery_T50_to_T100_20261120/config.json](results/length_recovery_T50_to_T100_20261120/config.json); [results/length_recovery_T50_to_T100_20261120/threshold.json](results/length_recovery_T50_to_T100_20261120/threshold.json); [results/length_recovery_T50_to_T100_20261120/completion/history.json](results/length_recovery_T50_to_T100_20261120/completion/history.json)
- Important figure files: 없음
- Status: saved_results; see run_manifest.json
- Purpose: 짧은 시계열의 길이 복원 및 teacher 평가.

## Existing analysis: lstm_official_checkpoint_convergence_20261019

- Result directory: [analysis_outputs/lstm_official_checkpoint_convergence_20261019](analysis_outputs/lstm_official_checkpoint_convergence_20261019)
- Important result files: [analysis_outputs/lstm_official_checkpoint_convergence_20261019/report.md](analysis_outputs/lstm_official_checkpoint_convergence_20261019/report.md); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/epoch_snapshots.csv](analysis_outputs/lstm_official_checkpoint_convergence_20261019/epoch_snapshots.csv); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/interval_changes.csv](analysis_outputs/lstm_official_checkpoint_convergence_20261019/interval_changes.csv); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/late_loss_trends.csv](analysis_outputs/lstm_official_checkpoint_convergence_20261019/late_loss_trends.csv); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/provenance.json](analysis_outputs/lstm_official_checkpoint_convergence_20261019/provenance.json); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/trajectory.csv](analysis_outputs/lstm_official_checkpoint_convergence_20261019/trajectory.csv)
- Important figure files: [analysis_outputs/lstm_official_checkpoint_convergence_20261019/late_learning_curves.pdf](analysis_outputs/lstm_official_checkpoint_convergence_20261019/late_learning_curves.pdf); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/late_learning_curves.png](analysis_outputs/lstm_official_checkpoint_convergence_20261019/late_learning_curves.png); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/learning_curves.pdf](analysis_outputs/lstm_official_checkpoint_convergence_20261019/learning_curves.pdf); [analysis_outputs/lstm_official_checkpoint_convergence_20261019/learning_curves.png](analysis_outputs/lstm_official_checkpoint_convergence_20261019/learning_curves.png)
- Status: existing_analysis_artifacts
- Purpose: 기존 분석 보고서·표·그림 확인.

## Existing analysis: lstm_w2_stability_20261014

- Result directory: [analysis_outputs/lstm_w2_stability_20261014](analysis_outputs/lstm_w2_stability_20261014)
- Important result files: [analysis_outputs/lstm_w2_stability_20261014/report.md](analysis_outputs/lstm_w2_stability_20261014/report.md); [analysis_outputs/lstm_w2_stability_20261014/w2_size_full.csv](analysis_outputs/lstm_w2_stability_20261014/w2_size_full.csv)
- Important figure files: [analysis_outputs/lstm_w2_stability_20261014/lstm_T100.png](analysis_outputs/lstm_w2_stability_20261014/lstm_T100.png); [analysis_outputs/lstm_w2_stability_20261014/lstm_T250.png](analysis_outputs/lstm_w2_stability_20261014/lstm_T250.png); [analysis_outputs/lstm_w2_stability_20261014/lstm_T50.png](analysis_outputs/lstm_w2_stability_20261014/lstm_T50.png); [analysis_outputs/lstm_w2_stability_20261014/lstm_mean_comparison.png](analysis_outputs/lstm_w2_stability_20261014/lstm_mean_comparison.png)
- Status: existing_analysis_artifacts
- Purpose: 기존 분석 보고서·표·그림 확인.

## ANN validation-ratio sweeps

- Purpose: validation allocation / w2 / data seed / model seed sensitivity.
- Status: saved per-run summaries; no new aggregate computed.
- Important figure files: 없음.

- Experiment: `ann_valratio_1to5_vs_1to1_5x5` (1801 directories); Result directory pattern: `results/ann_valratio_1to5_vs_1to1_5x5_T*`; example: [results/ann_valratio_1to5_vs_1to1_5x5](results/ann_valratio_1to5_vs_1to1_5x5); Important: 
- Experiment: `ann_valratio_fine_5x5` (601 directories); Result directory pattern: `results/ann_valratio_fine_5x5_T*`; example: [results/ann_valratio_fine_5x5](results/ann_valratio_fine_5x5); Important: 
- Experiment: `ann_valratio_fine_5x5_smoke` (7 directories); Result directory pattern: `results/ann_valratio_fine_5x5_smoke_T*`; example: [results/ann_valratio_fine_5x5_smoke](results/ann_valratio_fine_5x5_smoke); Important: 
- Experiment: `ann_valratio_fine_5x5_smoke_mps` (7 directories); Result directory pattern: `results/ann_valratio_fine_5x5_smoke_mps_T*`; example: [results/ann_valratio_fine_5x5_smoke_mps](results/ann_valratio_fine_5x5_smoke_mps); Important: 

## Requested research-flow coverage

아래 `code_only`는 관련 구현은 있으나 이 iMac 결과 트리 및 조회한 remote refs에서 대응 결과를 찾지 못했다는 뜻이다. `not_found`는 미실행이라는 뜻이 아니며, 맥북 등 다른 환경의 파일 확인이 필요하다.

| Experiment | Code / config | Result / status |
|---|---|---|
| Fixed-length ANN / LSTM / RNN | [scripts/run_ann_paper2019.py](scripts/run_ann_paper2019.py); [scripts/run_lstm_fixed200_calibration.py](scripts/run_lstm_fixed200_calibration.py); [scripts/run_rnn_paper2019_fixed200.py](scripts/run_rnn_paper2019_fixed200.py) | ANN/RNN results above; LSTM analysis_outputs/lstm_official_checkpoint_convergence_20261019 |
| 2-module / variants | [src/integration_order_lstm.py](src/integration_order_lstm.py); [src/integration_order_ablations.py](src/integration_order_ablations.py); [scripts/run_integration_order_ablations.py](scripts/run_integration_order_ablations.py) | code_only; inspect architecture definitions |
| hard-region / replay / margin | [src/integration_order_finetuning.py](src/integration_order_finetuning.py); [scripts/run_integration_order_finetuning.py](scripts/run_integration_order_finetuning.py); [scripts/analyze_integration_order_finetuning.py](scripts/analyze_integration_order_finetuning.py) | code_only |
| rho auxiliary | [src/lstm_rho_aux.py](src/lstm_rho_aux.py); [scripts/run_lstm_rho_aux.py](scripts/run_lstm_rho_aux.py) | code_only |
| rho regression / c regression | — | not_found (w2 calibration regressions are separate) |
| T250 teacher / length recovery | [src/length_recovery.py](src/length_recovery.py); [scripts/run_length_recovery.py](scripts/run_length_recovery.py); [scripts/run_length_recovery_head_ft.py](scripts/run_length_recovery_head_ft.py) | T50-to-T100 saved results above; T250 result not_found |
| Method1-1 / Method1-2 | [scripts/run_length_recovery_head_ft.py](scripts/run_length_recovery_head_ft.py) | code_only (method1_1 / method1_2 identifiers) |
| Method2 / Method3 | — | not_found |
| freeze vs finetune | [scripts/run_length_recovery_head_ft.py](scripts/run_length_recovery_head_ft.py); [scripts/run_integration_order_finetuning.py](scripts/run_integration_order_finetuning.py) | code_only; no comparison result found |
| MA(1) repeated LSTM experiment | — | not_found |
| AR(1) nuisance robustness | — | not_found |
| RNN architecture generalization | [scripts/run_rnn_paper2019_fixed200.py](scripts/run_rnn_paper2019_fixed200.py) | fixed-length RNN comparison above; recent repeated transfer experiment not_found |
| I(0)/I(1)/I(2) | [src/integration_order_lstm.py](src/integration_order_lstm.py); [scripts/run_integration_order_cycle.py](scripts/run_integration_order_cycle.py); [configs/integration_order_lstm_fixed_cycle_20261029.json](configs/integration_order_lstm_fixed_cycle_20261029.json) | code_only |
| I(0)/I(1) | [scripts/run_binary.py](scripts/run_binary.py); [configs/binary.yaml](configs/binary.yaml) | binary implementation exists; recent dedicated result not_found |

## File selection

- Added local result files: 10985; 118.3 MiB.
- Existing figures remain under `analysis_outputs/`; exact links above.
- Full original result directories remain on the iMac. A report checkout contains selected small files only.
- No training, analysis, plot generation or archive work was performed for this report commit.
