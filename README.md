# ATT 模型误差基准

独立 Git 仓库，用于对比 **ATT 预测性能与真实设备性能**，计算逐指令 MAE、MSE、RMSE、Bias。
这里的“结果”指性能周期/耗时；数值输出正确性是实测有效性的前置条件，不是本报告的 MAE/MSE 对象。

当前收录 75 个指令/API，每个 50 个不同输入配置，共 3,750 个样例。
覆盖 v35 显式评估函数、前次清单中的 v1/公共评估函数及 Select 别名；不包括仅用 UnitVector
占位估算的 API，也不把不同版本的同名 API 重复计为两条指令。
范围和来源在 `catalog.json`，每条注册记录保留源码位置、评估函数与模型类型。

**当前完成的是用例与对比工具，尚未完成 75 条指令全部上板适配。**

| 内容 | 状态 |
|---|---|
| 75 × 50 输入配置、可复现二进制输入生成 | 已提供；非 IsInf 配置需适配器验证约束 |
| 预测/实测 CSV、逐指令 MAE/MSE、完整度与逐点误差报告 | 已提供并通过本地单元测试 |
| IsInf 原生 bench、50 例批量 profiling 与冻结预测公式 | 已接入；当前 macOS 未编译/上板验证 |
| 其余 74 个 API 的原生 bench 和 ATT 预测调用适配器 | 尚未实现；可导入外部采集结果 |
| 真实设备的 3,750 点误差结果 | 未采集；绝不以模拟数据填充 |

## 本地使用

仅需 Python 3.9+ 标准库，无 pip 依赖。

```bash
python3 bench.py check
python3 -m unittest discover -s tests -v

# 准备全部指令；目录必须不存在，避免覆盖历史结果
python3 bench.py prepare results/my-run

# 或仅准备指定指令
python3 bench.py prepare results/add-run --instructions Add

# 生成真实输入字节和 SHA256；little-endian，每个 case 独立目录
python3 bench.py materialize inputs/all

# 回填 predictions.csv / measurements.csv 后计算报告
python3 bench.py report results/my-run
```

`report` 输出 `summary.csv`、`points.csv`、`report.json`、`report.md`。
返回码 0 表示该批次所有样例完整；2 表示仍有缺失点但报告已生成；1 表示数据格式/口径错误。
仓库中的 `results/planned/` 是全部用例的待测清单，不是实测结果。

## 输入覆盖与限制

每个 API 50 例，通常为两种 dtype × 25 个尺寸，包括 1、7、8、15、16、31、32、33、63、64、65、
127、128、129、255、256、257、511、512、513、1023、1024、2048、4096、8192。
输入参数、seed、shape、dtype 在 `cases/<API>.json` 中完整记录。

- 基础浮点计算默认使用有限正数，避免 Ln/Sqrt/Div/Pow 的非法输入域。
- IsInf/Isnan/IsFinite 包含 ±Inf、NaN、正负零和普通值；比较输出为 bool。
- 逻辑运算使用 bool；位运算使用整数；Cast 覆盖 fp16↔fp32。
- 归约提供二维输入及 axis，Broadcast/Transpose 提供输入输出 shape，Gather 提供合法索引。
- MatMul 使用 50 组不同 M/N/K；Nddma 提供 stride/repeats。

这些是**输入配置集合，不代表所有分支覆盖完毕或都已在硬件上合法运行**。
除 IsInf 外，每例标记 `adapter_validation_required`：接入时必须核实 API 签名、dtype、对齐、
UB、临时缓冲、分阶段归约和芯片约束。多阶段 ArgMax、FlashSoftmax、Cube 搬运等还需要适配器
补充中间张量/布局；Nddma 的二进制输入为逻辑紧凑布局，适配器需根据 gm_strides 装填物理缓冲。
不能直接把这些逻辑输入当作所有 AscendC API 的完整 ABI。

## 数据接口与统计口径

两份 CSV 使用相同列：

| 列 | 说明 |
|---|---|
| case_id | 与本批次 cases.json 严格匹配 |
| status | pending / failed / unsupported / ok |
| value | 预测值或一次实测值；非 ok 必须留空 |
| unit | cycles 或 us，同一条指令禁止混用 |
| scope | 如 AIV_VEC、AIV_MTE2、AIV_MTE3、AIC_MAC；必须与预测一致 |
| target | 完整设备/SoC 标识；同一指令不得混入其他设备 |
| source_commit | catalog 中记录的 ATT 版本，预测和实测必须匹配 |
| evidence | 原始日志/profiling/预测导出文件路径或索引；ok 必填 |
| repetition | 预测留空；每个实测 case 恰有 0..4 五次重复 |

不要将端到端 kernel 耗时直接与某条 Vector pipe 的预测周期比较，也不要按猜测频率换算。
某些搬运模型可能涉及不同时间口径，接入时必须确认后填写 unit/scope。
同一批次应固定设备、CANN、驱动、频率/功耗配置并在 manifest 中补充版本和运行条件。

设 `p_i` 是冻结的预测值，`m_i` 是 5 次有效实测的中位数：

```text
error_i = p_i - m_i
MAE  = sum(abs(error_i)) / N
MSE  = sum(error_i ** 2) / N
RMSE = sqrt(MSE)
Bias = sum(error_i) / N
```

MAE 单位为 cycles（或 us），MSE 为 cycles²（或 us²），不是百分比。
任意一次失败都使该 case 不完整；缺失、失败、不支持均计入未完成数，不用 0 参与平均。
允许报告有效子集的误差，但明确展示 `有效/计划` 与 `incomplete`。
不输出跨单位/跨设备混合的总体 MAE/MSE。
`report.json` 保留输入文件哈希；预测应在实测前冻结，不能用这 50 例重新拟合后再宣称验证误差。

## IsInf 上板入口

复用了 Graph-autofusion 已有 IsInf bench，位于 `native/isinf`，保留原版权与 LICENSE。
目标架构为该 bench 支持的 dav-3510。需 Linux Ascend 设备、匹配的 CANN/ASC CMake 包、
`msprof`、`npu-smi`，先加载 CANN 环境。

```bash
source "$ASCEND_HOME_PATH/set_env.sh"
python3 tools/run_isinf.py results/isinf-device-run \
  --source /path/to/graph-autofusion \
  --target '<完整SoC版本>'
```

编译限制 `-j 8`。每例单 block、单次 API 调用、5 次独立 profiling；每次检查 `VERIFY,PASS`。
实测值提取为 `aiv_total_cycles / Block Num * aiv_vec_ratio`。
保留全部 profiling 与日志，不复用其他批次。

预测器是当前 ATT **基线公式的 Python 转写**，不是实时调用 C++ ATT：
fp32→bool 为 `48 + 7*ceil(count/64)`，fp16→bool 为 `48 + 5*ceil(count/128)`。
仅适用于连续输入、call_count=1、原始基线参数；启动前校验 catalog 内 ATT 源文件哈希。
公式来自 IsInfPerf 的 VF head=20、标定 latency=28、MicroAPI 吞吐累加。
未用本仓库测试点拟合。设备专用覆盖参数或源码有变化时，必须更新并验证预测适配器。

该原生 bench 自带固定输入模式，不读取 materialize 生成的 .bin；两者均覆盖普通数及 ±Inf，
实际执行模式会记录到 manifest。原生 bench 的正确性验证以设备输出与 CPU golden 比较为准。
当前环境无法编译或检查真实 profiler 列名，运行失败会留下失败状态与日志。

## 来源与更新

`catalog.json` 固定原仓库 commit 与模型文件 SHA256；`tools/build_suite.py` 可从新 checkout
重新生成清单与输入配置。更新不等于模型/设备适配器自动支持，需要重新验证预测和 bench 的一致性。
本仓库不修改 Graph-autofusion 的模型、源码、拟合参数或构建树。
