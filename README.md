# ATT 模型误差基准

独立仓库，用于在 **Ascend 910B / Ascend 950、CANN 9.2.0** 上比较预测性能与实测性能。
每条指令 50 个不同输入配置，共 75 个 API × 50 = 3,750 例；两台设备共 7,500 个待测点。
MAE/MSE 衡量性能周期/耗时误差，数值输出正确性单独检查。

**运行、编译、生成用例和出报告均不依赖 Graph-autofusion checkout、Python 模块、共享库或构建产物。**
模型参数、公式实现、测试输入生成器、原生 bench 均保存在本仓库。
`catalog.json` 和 `models/provenance.json` 中的上游路径、commit、哈希只用于来源追溯，不在运行时访问。

## 两台设备如何运行

依赖：Linux、设备驱动、**CANN Toolkit 9.2.0**（含 ASC 编译工具链）、msprof、npu-smi、CMake、Python 3.9+。
Python 部分只用标准库。两台设备都复制这个仓库，加载各自 CANN 9.2.0 的 `set_env.sh`。

```bash
# 在 910B 机器上执行；--device 是逻辑 ACL 设备编号
python3 tools/run_device.py results/910b-run --profile 910b --device 0

# 在 950 机器上执行
python3 tools/run_device.py results/950-run --profile 950 --device 0
```

建议先验证一个 API 的完整 50 例：

```bash
python3 tools/run_device.py results/910b-add --profile 910b --device 0 --instructions Add
python3 tools/run_device.py results/950-add --profile 950 --device 0 --instructions Add
```

入口会依次检查实际设备及 CANN 版本、准备输入、冻结预测、以 `-j 8` 编译原生 bench、校验输出、
采集每例 5 次 profiling、输出 MAE/MSE 报告。每批次目录必须不存在，避免覆盖历史证据。
会检查 `aclrtGetSocName()` 的实际返回值，不接受用参数把 910B 标成 950，也不把 910/910_93 泛化为 910B。
`--device` 同时传给探测程序和被测程序；记录 `ASCEND_RT_VISIBLE_DEVICES`。

| Profile | 目标架构 | 模型来源 | 必须版本 |
|---|---|---|---|
| `910b` | `dav-2201` | 仓内冻结 v1 参数 | CANN 9.2.0 |
| `950` | `dav-3510` | 仓内冻结 v35 公式及参数 | CANN 9.2.0 |

ASC CMake 架构参数见 [CANN 9.2 构建文档](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.md)。
Profile 是本基准的目标配置，不代表已通过对应硬件验证。

## 当前覆盖边界

**尚未完成全部 75 条指令的设备适配，也没有本次双设备实测结果。**

| 内容 | 910B | 950 |
|---|---|---|
| 输入清单 | 75 × 50 | 同一组 75 × 50 |
| 原生基础 API 入口 | Abs/Add/Sub/Mul/Exp/Sqrt/Relu/Neg | 同左 |
| IsInf 原生入口 | 未接入 | 已接入 |
| 独立预测实现 | 上述 8 个 API 的 v1 线性参数，物理单位待确认 | 上述 8 个 API + IsInf，单位 cycles |
| 自动 MAE/MSE | 单位未确认，暂不计算 | 9 个 API 的有效实测点可计算 |
| 其余 API | 显式记录未接入 | 显式记录未接入 |
| 编译/上板实证 | 待设备验证 | 待设备验证 |

本地已验证 Python 流程、模型数值参考点、统计逻辑及独立性；开发机为 macOS，无 ASC/NPU，
原生 C++/ASC 编译和设备运行尚未验证。编译失败会保存日志并标记失败，不当作成功测量。
全量命令仍保留 3,750 行计划，未接入 API 标为 unsupported，因此在覆盖完成前最终退出码是 2。
`support.csv` 区分原生入口、预测器、单位确认及硬件验证状态。

**910B 的单位问题**：冻结 v1 表只定义 `k * 元素数 + b`，没有可追溯的 ns/cycles 单位声明。
其原始数值保存到 `prediction_details.json.raw_value`，不能借用 950 的周期单位，
也不能用猜测的 NPU 频率换算。当前仍可采集 8 × 50 个基础 API 的实测周期；报告会展示已测点数，
但 MAE/MSE 留空。需要补充该 v1 表的标定单位及 node/pipe 固定开销口径，才能启用可信比较。
模型文件中 `pipe_head=37.37` 单独记录，当前未擅自叠加到 node 预测。

冻结模型来自旧 ATT 实现，**没有宣称已针对 CANN 9.2.0 重新标定**；测试目的正是评估偏差。
不根据这 50 个评估样例重新拟合后再报告验证误差。

## 无设备时准备数据

```bash
python3 bench.py check
python3 tools/build_suite.py                  # 只读本仓库 catalog，重建 75 × 50 用例
python3 -m unittest discover -s tests -v

python3 tools/run_device.py results/910b-plan --profile 910b --prepare-only
python3 tools/run_device.py results/950-plan --profile 950 --prepare-only
python3 bench.py materialize inputs/all      # little-endian 二进制输入和 SHA256
```

`results/planned/` 是最初的通用清单；`results/910b-planned/` 和 `results/950-planned/` 是双设备待测清单。
这些目录没有实测值，不能作为实测报告使用。

基础 API 和 IsInf 的原生 runner 都读取由 case 定义生成的 `.bin`，运行前固定 seed/shape/dtype/参数，
输出与 host golden 比较。输入覆盖小尺寸、向量宽度边界、尾块和更大规模。
其他 API 的逻辑配置还需适配器核实 dtype、对齐、临时缓冲和布局；多阶段 ArgMax、FlashSoftmax、
Cube 搬运尚不能把这些配置直接当作完整 ABI。Nddma 紧凑逻辑输入需按 stride 装填物理缓冲。

## 报告与两机对比

```bash
python3 bench.py report results/910b-run
python3 bench.py report results/950-run

# 把两台机器的结果目录复制到同一台机器后执行
python3 tools/compare_devices.py results/910b-run results/950-run \
  --output results/device-comparison.csv
```

逐设备生成 `summary.csv`、`points.csv`、`report.json`、`report.md`。
对比工具验证两份结果均声明 CANN 9.2.0，且包含完全相同的输入定义；分别展示两设备的 MAE/MSE，
不把两代硬件的数据混成一个总体误差。空值表示尚不能计算，不表示零误差。

每个 case 取 **5 次有效测量的中位数**。任一次失败使该 case 不完整。

```text
error_i = prediction_i - median(measurement_i[0..4])
MAE  = mean(abs(error_i))
MSE  = mean(error_i ** 2)
RMSE = sqrt(MSE)
Bias = mean(error_i)
```

MAE 单位为 cycles 或 us，MSE 为 cycles² 或 us²，不是百分比。
报告显示“可比较 / 已测 / 计划”三个数量；部分完成时仍可输出有效子集误差，但标记 incomplete。
返回码：0=完整；2=报告已生成但有未完成点；1=环境、输入或数据口径错误。

当前设备采集使用单 block、冷启动、单次 API 调用的 `AIV_VEC` 口径：
`aiv_total_cycles * aiv_vec_ratio`（要求 Block Num=1），显式启用 `PipeUtilization`。
包含原生 wrapper 的向量侧开销；不以 kernel 总时长代替 pipe 周期。
Profiler 没有必需字段、没有唯一目标 kernel 行、正确性校验失败或计数非正时标记失败。
所有 profiling、命令与日志保留在批次目录。两种架构在 CANN 9.2.0 上的实际 profiler 字段仍需上板核验。

## 文件与数据契约

- `profiles/`：设备架构、SoC 匹配规则、CANN 版本、入口覆盖。
- `models/`：冻结模型参数及来源；`model.py`：独立预测公式，无外部依赖。
- `native/basic/`、`native/isinf/`：仅依赖 CANN 的原生程序。
- `cases/`：每 API 50 例；`tools/build_suite.py`：从本地目录重生成。
- 每批次保存一份模型快照、profile、实际 SoC/CANN 版本证据、设备编号、runner/输入文件哈希。
- 预测在测量前保存哈希；报告阶段拒绝已被修改的预测文件。

`predictions.csv` / `measurements.csv` 使用相同列：
`case_id,status,value,unit,scope,target,source_commit,evidence,repetition`。
`status` 为 pending/failed/unsupported/ok；非 ok 的 value 必须为空。
每个实测 case 的 repetition 为 0..4，预测 repetition 为空。
成功点必须有证据索引，target 必须与批次实际 SoC 一致；同一指令不混用单位、scope 或设备。
`source_commit` 是模型来源标识，不要求对应仓库存在。

## 来源与许可证

原 IsInf bench 保留版权声明，适用仓内 LICENSE。
新增代码提供统一设备选择、二进制输入和错误检查；模型参数按同一许可证保存，来源见 `NOTICE.md`。
本仓库无自动拉取原仓库、Git 子模块、网络安装或运行时源码解析流程。
