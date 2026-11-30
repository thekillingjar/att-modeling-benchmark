# 独立预测覆盖

可比较预测：610/750；其中原始占位模型：0。

原始占位模型的值来自 ATT 注册表，不代表专用模型。排除原因不会被替换成零预测。

| API | 可比较/计划 | 占位模型点数 | 排除原因 |
|---|---:|---:|---|
| DropOut | 10/10 | 0 | — |
| MatMul | 0/10 | 0 | original_MatmulCompute_predicts_AIC_MTE2_not_measured_AIC_MAC (10) |
| ArgMax | 0/10 | 0 | no_ArgMax_V2_evaluator_registered_in_frozen_ATT (10) |
| ArgMaxMultiRPhase1 | 0/10 | 0 | no_ArgMax_V2_evaluator_registered_in_frozen_ATT (10) |
| ArgMaxMultiRPhase2 | 0/10 | 0 | no_ArgMax_V2_evaluator_registered_in_frozen_ATT (10) |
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
| All | 10/10 | 0 | — |
| Any | 10/10 | 0 | — |
| BitwiseAnd | 10/10 | 0 | — |
| Broadcast | 10/10 | 0 | — |
| Cast | 10/10 | 0 | — |
| Ceil2Int | 0/10 | 0 | ATT_models_Ceil2IntExtend_saturating_cast_but_native_calls_basic_Cast (10) |
| ClipByValue | 10/10 | 0 | — |
| Div | 10/10 | 0 | — |
| Eq | 10/10 | 0 | — |
| Erf | 10/10 | 0 | — |
| Exp | 10/10 | 0 | — |
| FloorDiv | 10/10 | 0 | — |
| Gather | 10/10 | 0 | — |
| Ge | 10/10 | 0 | — |
| Gelu | 10/10 | 0 | — |
| Gt | 10/10 | 0 | — |
| IsFinite | 10/10 | 0 | — |
| IsInf | 10/10 | 0 | — |
| Isnan | 10/10 | 0 | — |
| Le | 10/10 | 0 | — |
| LeakyRelu | 10/10 | 0 | — |
| Ln | 10/10 | 0 | — |
| Load | 10/10 | 0 | — |
| LogicalAnd | 10/10 | 0 | — |
| LogicalNot | 10/10 | 0 | — |
| LogicalOr | 10/10 | 0 | — |
| Lt | 10/10 | 0 | — |
| Max | 10/10 | 0 | — |
| Maximum | 10/10 | 0 | — |
| Mean | 5/10 | 0 | upstream_reduce_requires_fp32_but_native_API_runs_fp16 (5) |
| Min | 10/10 | 0 | — |
| Minimum | 10/10 | 0 | — |
| Mul | 10/10 | 0 | — |
| Nddma | 10/10 | 0 | — |
| Ne | 10/10 | 0 | — |
| Neg | 10/10 | 0 | — |
| Pow | 10/10 | 0 | — |
| Prod | 5/10 | 0 | upstream_reduce_requires_fp32_but_native_API_runs_fp16 (5) |
| Reciprocal | 10/10 | 0 | — |
| ReduceAll | 10/10 | 0 | — |
| ReduceAny | 10/10 | 0 | — |
| ReduceMax | 10/10 | 0 | — |
| ReduceMean | 5/10 | 0 | upstream_reduce_requires_fp32_but_native_API_runs_fp16 (5) |
| ReduceMin | 10/10 | 0 | — |
| ReduceProd | 5/10 | 0 | upstream_reduce_requires_fp32_but_native_API_runs_fp16 (5) |
| ReduceSum | 5/10 | 0 | upstream_reduce_requires_fp32_but_native_API_runs_fp16 (5) |
| Relu | 10/10 | 0 | — |
| RemovePad | 10/10 | 0 | — |
| Rsqrt | 10/10 | 0 | — |
| Select | 10/10 | 0 | — |
| Sigmoid | 10/10 | 0 | — |
| Sign | 10/10 | 0 | — |
| Sqrt | 10/10 | 0 | — |
| Store | 10/10 | 0 | — |
| Sub | 10/10 | 0 | — |
| Sum | 5/10 | 0 | upstream_reduce_requires_fp32_but_native_API_runs_fp16 (5) |
| Tanh | 10/10 | 0 | — |
| Transpose | 10/10 | 0 | — |
| Ub2ub | 10/10 | 0 | — |
| Where | 10/10 | 0 | — |
