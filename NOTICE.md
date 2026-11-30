# 来源与许可证

`native/vendor/` 中的独立扩展头来自 Graph-autofusion commit
`1280f79e696805cf470afe407e796d5ee9265009`，保留原版权声明，适用仓内
CANN Open Software License Agreement Version 2.0。逐文件来源及 SHA256 见该目录的 manifest.json。
这些头随仓分发，不需要原仓库存在。

`native/common/cube_context.h` 的矩阵 primitive 顺序参考 CANN asc-devkit `v9.2.0`
commit `a63d5261c7c8077a0081e867f43a0e884fec066b` 的
`examples/01_simd_cpp_api/01_utilities/09_log/log.asc`，按同一许可证保留来源，
Copyright (c) 2025 Huawei Technologies Co., Ltd.；本基准增加目标阶段重复、cache hint 和独立 host。
官方头文件的接口证据见 `native/source_provenance.json`，不把整个 asc-devkit 作为依赖或子模块。

`models/910b.json` 的参数来自同版本 Graph-autofusion 的 perf_param_v1.cpp；
`models/950.json` 和 model.py 的公式来自 perf_param_v2.cpp、ascendc_regbase_perf.cpp 及相关 helper。
这些派生模型按同一许可证保存，Copyright (c) 2025–2026 Huawei Technologies Co., Ltd.。
模型注册名称、路径、commit 和哈希仅为历史来源标识，运行时不读取原仓库源码。

`models/v1_table.json`、`v2_table.json`、`v2_micro.json`、`v2_recipes.json`、`nddma_params.json`
保存同版本 ATT 参数与公式项；`att_predictions.py` 是对应数值公式的派生实现，适用同一许可证。
`models/source/` 保留核对过的原始 C++ 证据副本，原版权声明不变；这些文件不编译也不在运行时解析。

旧的 native/basic 和 native/isinf 两个样例入口已被 native/api 中的具名 API 入口及统一 host 替代。
仓内 planned 结果只包含待测记录与 CPU golden，不含虚构的设备测量。
