# 来源

`native/isinf/isinf_perf_bench.asc` 和 `native/isinf/CMakeLists.txt` 复制自 Graph-autofusion
`autofuse/att/modeling/vector/elewise/isinf/tools/`，保留原始版权声明，适用仓库 LICENSE 中的
CANN Open Software License Agreement Version 2.0。

模型注册名称、源码位置与基线公式来源于 `catalog.json` 记录的 Graph-autofusion 版本。
本仓库中的结果模板不包含虚构实测数据。

`models/910b.json` 的参数来自该版本的 `perf_param_v1.cpp`；`models/950.json` 的参数和
`model.py` 的公式转写来自 `perf_param_v2.cpp`、`ascendc_regbase_perf.cpp` 和性能计算 helper。
这些模型派生数据按同一 CANN Open Software License Agreement Version 2.0 保存，
Copyright (c) 2025–2026 Huawei Technologies Co., Ltd.；上游文件哈希见 `models/provenance.json`。
它们是仓内快照，运行时不读取上游源码。

相对原始副本，IsInf bench 新增设备编号、二进制输入读取和 ACL 失败检查，CMake 去除未使用的库依赖。
