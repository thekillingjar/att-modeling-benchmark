# 独立预测覆盖

可比较预测：580/750；其中原始占位模型：160。

原始占位模型的值来自 ATT 注册表，不代表专用模型。排除原因不会被替换成零预测。

| API | 可比较/计划 | 占位模型点数 | 排除原因 |
|---|---:|---:|---|
| DropOut | 10/10 | 0 | — |
| MatMul | 0/10 | 0 | original_MatmulCompute_predicts_AIC_MTE2_not_measured_AIC_MAC (10) |
| ArgMax | 10/10 | 0 | — |
| ArgMaxMultiRPhase1 | 10/10 | 0 | — |
| ArgMaxMultiRPhase2 | 10/10 | 0 | — |
| FlashSoftmax | 10/10 | 0 | — |
| MoveGmToL1 | 0/10 | 0 | original_copy_model_single_call_vs_paired_stage_difference_including_barriers (10) |
| MoveL0cToGm | 0/10 | 0 | original_copy_model_single_call_vs_paired_stage_difference_including_barriers (10) |
| MoveL0cToL2 | 0/10 | 0 | original_copy_model_single_call_vs_paired_stage_difference_including_barriers (10) |
| MoveL1ToL0a | 0/10 | 0 | original_copy_model_single_call_vs_paired_stage_difference_including_barriers (10) |
| MoveL1ToL0b | 0/10 | 0 | original_copy_model_single_call_vs_paired_stage_difference_including_barriers (10) |
| MoveL2ToL1 | 0/10 | 0 | original_copy_model_single_call_vs_paired_stage_difference_including_barriers (10) |
| ZerosLike | 10/10 | 0 | — |
| Abs | 10/10 | 0 | — |
| Add | 10/10 | 0 | — |
| All | 10/10 | 10 | — |
| Any | 10/10 | 10 | — |
| BitwiseAnd | 10/10 | 10 | — |
| Broadcast | 10/10 | 0 | — |
| Cast | 10/10 | 0 | — |
| Ceil2Int | 0/10 | 0 | no_Ceil2Int_evaluator_registered_in_original_v1 (10) |
| ClipByValue | 10/10 | 10 | — |
| Div | 10/10 | 0 | — |
| Eq | 10/10 | 0 | — |
| Erf | 10/10 | 0 | — |
| Exp | 10/10 | 0 | — |
| FloorDiv | 10/10 | 10 | — |
| Gather | 10/10 | 0 | — |
| Ge | 10/10 | 0 | — |
| Gelu | 10/10 | 10 | — |
| Gt | 10/10 | 0 | — |
| IsFinite | 10/10 | 10 | — |
| IsInf | 0/10 | 0 | no_IsInf_evaluator_registered_in_original_v1 (10) |
| Isnan | 10/10 | 10 | — |
| Le | 10/10 | 0 | — |
| LeakyRelu | 10/10 | 10 | — |
| Ln | 10/10 | 10 | — |
| Load | 10/10 | 0 | — |
| LogicalAnd | 10/10 | 0 | — |
| LogicalNot | 10/10 | 0 | — |
| LogicalOr | 10/10 | 0 | — |
| Lt | 10/10 | 0 | — |
| Max | 10/10 | 10 | — |
| Maximum | 10/10 | 0 | — |
| Mean | 10/10 | 10 | — |
| Min | 0/10 | 0 | registered_WholeReduce_primitive_differs_from_benchmark_highlevel_AR (10) |
| Minimum | 10/10 | 0 | — |
| Mul | 10/10 | 0 | — |
| Nddma | 0/10 | 0 | hardware_api_unavailable (10) |
| Ne | 10/10 | 0 | — |
| Neg | 10/10 | 0 | — |
| Pow | 10/10 | 10 | — |
| Prod | 10/10 | 10 | — |
| Reciprocal | 10/10 | 0 | — |
| ReduceAll | 0/10 | 0 | upstream_v1_logical_reduce_rejects_uint8_benchmark (10) |
| ReduceAny | 0/10 | 0 | upstream_v1_logical_reduce_rejects_uint8_benchmark (10) |
| ReduceMax | 10/10 | 0 | — |
| ReduceMean | 0/10 | 0 | upstream_v1_reduce_formula_is_RA_but_benchmark_is_AR (10) |
| ReduceMin | 10/10 | 0 | — |
| ReduceProd | 0/10 | 0 | upstream_v1_reduce_formula_is_RA_but_benchmark_is_AR (10) |
| ReduceSum | 0/10 | 0 | upstream_v1_reduce_formula_is_RA_but_benchmark_is_AR (10) |
| Relu | 10/10 | 0 | — |
| RemovePad | 10/10 | 0 | — |
| Rsqrt | 10/10 | 0 | — |
| Select | 10/10 | 0 | — |
| Sigmoid | 10/10 | 10 | — |
| Sign | 10/10 | 0 | — |
| Sqrt | 10/10 | 0 | — |
| Store | 10/10 | 0 | — |
| Sub | 10/10 | 0 | — |
| Sum | 0/10 | 0 | registered_WholeReduce_primitive_differs_from_benchmark_highlevel_AR (10) |
| Tanh | 10/10 | 0 | — |
| Transpose | 10/10 | 10 | — |
| Ub2ub | 10/10 | 0 | — |
| Where | 10/10 | 0 | — |
