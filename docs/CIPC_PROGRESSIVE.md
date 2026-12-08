# C-IPC 上的 PD / PD++ 复现

## 2026-12-02：当前层 Hessian 修正与兔子同条件重跑通过

按用户要求修正 CPU 桥接。`cipc_prepare_pd.py` 现在只替换膜能/弯曲能的能量与梯度路径；
`Compute_IncPotential_Hessian` 整段保持固定上游源码不变，包括当前层膜能、弯曲、应变、接触、
摩擦、质量和边界投影。原生膜能/弯曲的 `projectSPD` 分支调用 `makePD`，将负特征值截为0。
完整 PSQ 试探能量与冻结偏移梯度不变。Python 的 order=2 限制矩阵仅留作导数诊断/反例对照。

独立构建 `/opt/cipc-pd-hessian-v2`，桥接版本2，manifest标记
`elastic_hessian=current_level_native_projected`。默认CPU入口改用新路径；加载器拒绝旧变体。
旧二进制、旧结果和下文历史记录均保留。新的原生方向检查
`scripts/cipc_check_current_hessian.py` 将实际求解方向分别代入当前层矩阵、旧限制细层矩阵和
漏掉弯曲的矩阵；仅当前层完整矩阵应满足线性系统。

独立新库 SHA256：`1a8d99b8117defaeaf3ba227e3d1a6d68a36cc3d3edc1bb6d202ff00df65ecd0`。
实际方向检查已通过：当前层矩阵残差最大 `1.91e-15`，旧细层限制矩阵残差
`0.368–0.667`，漏掉弯曲时为 `0.320–0.646`。代理回调只收到 order=0/1，
非零PSQ偏移场景，弯曲倍率100仅用于放大缺失弯曲的负例，未用于正式兔子。
证据：`output/cipc_current_hessian_check_20261202/audit.json`。

7组原生集成回归全部通过，包含恒等代理/Direct、三种三层更新、非平面初态、固定点、
真实接触；恒等代理与Direct最大差 `1.73e-18 m`。
证据：`output/cipc_current_hessian_regression_20261202/validation.json`。
原生代理导数诊断也通过；其中限制细层Hessian只检查导数，不是新求解器的矩阵。
另新增源码回归测试，确认整个 `Compute_IncPotential_Hessian` 与上游逐字相同。

兔子同条件重跑：`output/cipc_pd_bunny_current_hessian_L01_20261202`，Semi、L0/L1、
各60步、dt=.01、tol=1e-4；沿用 `bunny_planar_fixed_assets_20261127_v2` 与旧场景材料，
无地板、无额外预览早停。先隔离Hessian修正的影响，再制作带底座的新demo场景。

重跑已完成：L0 1443顶点、L1 2656顶点，各60步/0.6秒，120步均正常原生返回，
逐步末三次实际残差也全部低于原容差1e-4，未使用预览早停或预算耗尽接受。
两层各61个双精度保存状态独立静态相交检查全部通过；最大主拉伸分别
1.05525317 / 1.05376018，低于1.068。首次接触均为0.14秒，单步最大Newton
144 / 174次。两层代理评估次数分别为 [7485,1975,0] / [7067,2259,0]，
实际求解没有调用限制细层Hessian。整次墙钟530.88秒，未做隔离重复，不作加速结论。
层间延拓位置差最大RMS 2.271mm、末帧0.893mm。

检查0.30秒与0.60秒实际渲染：先披覆起皱、随后下滑，未形成静态平衡；此场景无地板。
这验证当前Hessian修正及该两层场景，不表示所有论文场景或新底座demo已完成。
静态相交检查不等价于独立连续CCD认证。

- [同步动画](../output/cipc_pd_bunny_current_hessian_L01_20261202/report/trajectory.gif)
- [几何及原生日志审计](../output/cipc_pd_bunny_current_hessian_L01_20261202/report/audit.json)
- [完整运行参数和来源](../output/cipc_pd_bunny_current_hessian_L01_20261202/run.json)

## 2026-12-01：Hessian 忠实性审计纠正

用户指出后已核实：当前 C-IPC 粗层实现不符合本项目声明遵循的 PSQ §4.5 / Algorithm 1 第7行。论文使用当前层势能 `E_l=Psi_l+B_l+D_l+S_l` 的投影Hessian构造求解矩阵；当前桥接却把粗层膜能、弯曲的Hessian替换为 `U^T H_fine U`（细层元素先PSD投影），同时保留当前层惯性/约束项。能量和近似梯度使用细层代理，不意味着求解矩阵也应使用细层代理Hessian。

证据：`tmp/pdfs/psq-combined-current.txt:375-381,1001-1019,1699-1710`；实际替换在 `scripts/cipc_prepare_pd.py` 的 Energy/Gradient/Hessian 三分支以及弯曲分支屏蔽，矩阵限制在 `scripts/cipc_pd.py` 的 `NativeProxy.__call__`。`docs/PAPER_ALIGNMENT.md` 已规定当前层Hessian，但新增C-IPC接入时未遵循，属于实现回退。

撤回此前“忠实核心复现已通过”的判断。已完成的L1/L2/L3落地结果应标为“投影细层Hessian变体”的运行/几何验证；有限差分、收敛和无静态相交只证明这些检查通过，不能证明与论文算法一致。最细层恒等映射虽无此Hessian区别，仍继承了变体父轨迹，不能单独证成整条层级复现。当前完整一折已在第266个已接受步后通过STOP退出，保留结果，不覆盖原始实验记录；运行器将人为中断记作`failed / InterruptedError`，此次退出不是数值失败。

尚未修正实现或重跑。正确修复应保留细层代理能量、冻结偏移近似梯度和完整代理线搜索，恢复当前层原生弹性Hessian，与当前层惯性、接触、摩擦、应变项组装；核对原生PSD处理后另建构建，并从L1初态重跑。下文旧记录是变体实现历史，不再构成论文忠实性验收。

2026-11-30：用户确认新增以原生 C-IPC 为底座的独立复现路线。目标是将 PD / PD++ 的多层算法接入 C-IPC，而不是仅在 libuipc 中模拟 C-IPC 的材料或约束。

## 2026-12-01 原生接入

已新增 `native/cipc/pd_hooks.h` 和独立构建脚本，将以下路径接入原生 C-IPC：

- 当前层求解器的 `Xtilde` 接受 Semi、Full、VelPro 跨层预测；原生重力项仍只加入一次。真实 `Xn` 保留用于摩擦及速度更新。
- 当前层膜能和弯曲能替换为最细网格的原生 C-IPC 膜能和铰链弯曲能。PSQ 在 Python 中计算 `P(x)`；原生 C++ 返回能量、梯度与 Hessian，随后用 `Uᵀg`、`UᵀHU` 限制回当前层。
- 每个试探位置重新计算完整 PSQ 能量；导数采用论文参考实现已有的冻结偏移约定。原生细层元素先做 SPD 投影，再限制 Hessian。
- 接触、摩擦、CCD、当前层应变屏障、质量矩阵、Newton 及线搜索仍由 C-IPC 执行。跨层轨迹保存为双精度 NPY，不经过舍入的 OBJ。
- 默认停止条件为 C-IPC 原生逻辑（包括微小线搜索步长下的特殊分支）；实际末三次残差只作诊断，不再决定接受。Newton 预算耗尽仍抛出失败，不记为接受步。衣服运行器现可显式开启粗层预览早停，详见下段；最细层和Direct仍保持原生停止规则。

这是 CPU 参考接入，Python/SciPy 负责映射和稀疏限制，不能用于宣称 GPU 加速。当前没有自动安全细化修复，层间一致性权重为零；材料、网格和边界仍须针对论文场景核实。

粗层早停试验：独立构建 `/opt/cipc-preview`，`cipc_run_shirt.py --preview-gamma 1e-8`。按PSQ 2023 Algorithm 1的微小线搜索步长退出结构，在当前方向未达容差、几何可行步长充足而能量回溯步长极小时保留搜索前位置，结束该粗层时间步。gamma数值是明确记录的试验选择，不声称论文给定。每步 `preview_stop` 与 `converged` 分开，不能把预览接受当成严格收敛。最细层配置被API拒绝，未完成的移动DBC惩罚不触发该退出，预算失败仍不接受。专项原生测试及默认关闭早停的7组回归通过，衣服实测见 `docs/SHIRT_REPRODUCTION.md`。

2026-12-01 停止逻辑纠正：之前强制三个实际日志残差达标，以及 `/opt/cipc-shirt-pd` 禁用原生特殊分支的实验，是额外工程限制，不是论文要求。当前运行器拒绝加载该 strict-history 变体，使用 `/opt/cipc-pd`；已核对其 `IMPLICIT_EULER.h` 除预测接口和失败预算检查外与固定版本上游完全相同。源码准备脚本不再提供 `--strict-history`。7 组原生回归重新通过，见 `output/cipc_native_stop_regression_20261201/validation.json`。

PD 2024 第 9 页求解段明确采用 Li et al. 2021 的 `1e-3` 容差，预览层还允许罕见的无下降停止；最细层只按容差停止。PD++ 的 `1e-4` 出现在一致性分析实验上下文，不应据此替换所有场景配置。这次衣服落地实验使用 `PNTol=1e-3`，原生记录的是 Newton 方向在自由节点上的 RMS 再除以时间步长，而不是能量梯度范数。原文可查 `papers/Zhang 等 - 2024 - Progressive Dynamics for Cloth and Shell Animation.pdf` 第 9 页、`tmp/pdfs/paper2.txt:953-958`。

WSL 经用户授权重启后已恢复，原版 JGSL 可加载。扩展已在 `/opt/cipc-pd` 成功构建，原版 `/opt/cipc-baseline` 保留。本次安装 Ubuntu `python3-scipy` 供映射使用；编译采用 GCC 11、`-O1 -DNDEBUG` 和单编译任务，属于功能验证构建。

### 构建与运行

衣服相邻层 VelPro 入口新增 `cipc_run_shirt.py --level 2 --parent COMPLETED_L1`。它读取同场景已完成的 L1 双精度轨迹，采用 `x2[n] + U12*(x1[n]-x1[n-1])` 作为 C-IPC 的外力前惯性预测；零初速首步直接使用 `x2[0]`，重力由原生接口加入一次。L2 使用自身质量、接触和应变屏障，弹性使用 L2→L3 PSQ。保留当前层水平初值，不添加一致性势能。启动前核对父层完成状态、材料、dt、共同平移、输入/网格哈希、原生二进制、初态延拓及父层早停标记；父轨迹摘要写入子层记录。该入口当前仅支持无夹爪落地场景，不会自动继续旧叠衣夹爪动作。

同一入口现支持 `--level 3 --parent COMPLETED_L2 --preview-gamma 0`。最细层使用恒等PSQ映射（`P=U=I`，偏移为0），调用L3自身的原生膜能、弯曲能及导数，未采用粗层冻结偏移近似。最细层明确拒绝非零预览早停阈值；只有原生求解完成才接受，Newton预算耗尽仍为失败。跨层速度映射为U23，与弹性恒等映射分开。7组原生回归通过，恒等映射与Direct轨迹最大差2.18e-11米，记录于 `output/cipc_L3_identity_regression_20261201/validation.json`。

L3衣服落地实测已完成72步/0.6秒，全部原生收敛，73帧静态相交与应变检查通过。输出 `output/cipc_shirt_drop_velpro_L3_20261201`，完整数据与限制见 `docs/SHIRT_REPRODUCTION.md` 的L3节；本次未运行夹爪折叠或Direct L3对照。

在 WSL 的项目目录下：

```bash
python3 scripts/cipc_build_pd.py
python3 scripts/cipc_run_pd.py --assets ASSET_DIR --output NEW_OUTPUT --levels 2 --method semi --steps 10
```

`--method` 支持 `direct`、`semi`、`full`、`velpro`。Direct 使用各层原生弹性；渐进方法在所有层使用本次选定最细层的代理弹性。输入为 `mesh_k.npz`、相邻 `map_k_j.npz`，非嵌套层级需要相应 `anchors_k_j.npy`；可选 `bunny.npz` 作为固定障碍物。地板需要显式作为障碍网格提供，不会自动添加。

修改桥接头文件后先执行 `python3 scripts/cipc_prepare_pd.py --destination /opt/cipc-pd/source --refresh-hook`，再构建。源码准备检查上游文件 SHA256；运行入口检查构建记录中的二进制与源码清单摘要，防止误加载旧 Direct 模块。

实际原生验收入口：

```bash
python3 scripts/cipc_check_native_proxy.py --output NEW_DERIVATIVE_OUTPUT
python3 scripts/cipc_validate_pd.py --output NEW_VALIDATION_OUTPUT
```

### 验证记录

- Python 侧 8 项测试通过：输入完整性、冻结代理梯度/Hessian、非零偏移、三层恒速预测、未收敛与 NaN 残差拒绝。
- [原生导数检查](../output/cipc_pd_derivatives_20261201/audit.json)通过：包含非零 PSQ 偏移，冻结梯度相对误差 `1.78e-8`，Hessian 方向导数相对误差 `3.27e-10`；投影后 Hessian 最小特征值 `-1.44e-20`，处于数值舍入范围。
- [7 组原生集成测试](../output/cipc_pd_validation_20261201/validation.json)通过：恒等代理与原生 Direct（固定左边界，各 4 步）；Semi、Full、VelPro 三层自由落体（每层 4 步）；非零 PSQ 偏移的三层固定边界布料（每层 4 步）；两层布料落到固定平面（每层 12 步），两层均发生原生接触。
- 恒等代理与 Direct 最大位置差 `2.1844e-11 m`；三种方法三层自由落体的最大解析误差均不超过 `2.154e-12 m`。小网格分别为 9、25、81 顶点。接触验收检查接受顶点位于地板上方，但不是独立连续 CCD 认证。
- [当前兔子资产两层短测](../output/cipc_pd_bunny_L01_20261201/run.json)通过：Semi、L0 1443 顶点 → L1 2656 顶点，每层 2 步，所有步骤严格收敛。末三残差最大值分别约 `7.13e-12`、`2.44e-11`；原生接触计数均为零，因此只证明真实资产加载、PSQ 与跨层求解入口正常，未验收完整披覆阶段。
- 以上是可运行的多层接入与小规模数值验收，不等于完整论文场景、所有预览停止策略或性能复现完成。

## 兔子两层接触与披覆（2026-12-01）

已完成当前修正资产的 Semi-diagonal（PD）两层实验，每层 60 步、`dt=0.01 s`，物理时段 0–0.6 秒。本次最细代理是 L1（2656 顶点），不是原始 L7 90K 网格；L0 为 1443 顶点。沿用此前短测的参数：E=30000、密度200、泊松比0.3、厚度0.00007 m、摩擦0.3、应变上限1.068、激活1.034，当前层接触，无地板，所有层严格收敛。

运行：`output/cipc_pd_bunny_drape_L01_20261201`。共120个接受步；原生模块 SHA256 为 `e1b2d578a1aa71d34a20e06af15b2e94e38edbbc7662c1ac1bff51f923e39cce`，与接入验收版本一致，运行器源码摘要未变化，没有为通过本次实验修改求解参数。

| 指标 | L0 | L1 |
| --- | --- | --- |
| 首次原生接触 | 0.14 s | 0.14 s |
| 最大主拉伸 | 1.055242 | 1.053761 |
| 峰值接触约束数 | 296 | 445 |
| 单步最大 Newton 次数 | 59 | 172 |
| 最差接受残差（上限1e-4） | 9.991472e-5 | 9.939237e-5 |
| 独立静态相交检查失败帧 | 0 / 61 | 0 / 61 |
| 累计求解及单步保存时间 | 156.18 s | 310.76 s |

整次程序墙钟467.93 s（约7.8分钟）；未做隔离重复计时，不作为性能对照。逐步原生残差、Newton计数与运行记录交叉核对一致。全部双精度接受状态有限；主拉伸由NPY重新计算；用IPC Toolkit对每一帧的布料、兔子及自交做独立静态三角网格检查，均未检出相交。此项不是连续时间CCD独立认证。

L1 与 `P(L0)` 的 RMS 位置差全程最大2.293 mm，末帧1.019 mm，没有出现明显跨层失稳。实际抽帧显示0.23秒开始形成明显褶皱，0.30秒披覆兔子，随后向下垂落；0.60秒兔子头部已露出，布料仍与身体部分接触并继续滑落。两层形态接近，L1褶皱更细。**在本次观察窗口内，接触、披覆和数值检查表现正常；并非静态平衡或稳定落地结果。** 无地板条件下布料最低处约z=-0.732 m，不能把低于兔子底部直接解释为穿透。

- [同步慢放动画](../output/cipc_pd_bunny_drape_L01_20261201/report/trajectory.gif)
- [0.30秒披覆图](../output/cipc_pd_bunny_drape_L01_20261201/report/frame_030.png)
- [0.60秒滑落图](../output/cipc_pd_bunny_drape_L01_20261201/report/final.png)
- [应变、接触及收敛曲线](../output/cipc_pd_bunny_drape_L01_20261201/report/metrics.png)
- [完整检查结果](../output/cipc_pd_bunny_drape_L01_20261201/report/audit.json)

复跑命令（WSL，选择新的输出目录）：

```bash
python3 scripts/cipc_run_pd.py --assets output/bunny_planar_fixed_assets_20261127_v2 --output output/cipc_pd_bunny_drape_NEW --levels 2 --method semi --steps 60 --threads 4
```

Windows报告入口：`.venv/Scripts/python.exe scripts/cipc_report_pd.py output/cipc_pd_bunny_drape_NEW --assets output/bunny_planar_fixed_assets_20261127_v2`。

## 2026-11-30 基础状态（历史记录）

- 原生来源为 `ipc-sim/Codim-IPC`，固定 commit `9c6cbe3a5bef09a967ca8d420056adfafdf1fc9a`。现有源码、依赖清单与构建入口位于 `native/cipc/`。
- 已有 90K 单层 Direct 历史实验，`output/cipc_bunny_native_90k/run.json` 记录完成 400 步。该实验没有地板、没有 PSQ 或渐进耦合；具体结果见 [原生 C-IPC 基准](CIPC_NATIVE_BUNNY.md)。不能据此声称 C-IPC 多层复现已完成。
- 导出器现在接受 `--level`，运行器从输入清单获取顶点数，支持逐层 Direct 基线。原有默认仍为 L7，材料和求解参数保持原有设置。
- 报告从本次输入清单选取网格，并核对源文件 SHA256；跨 Windows/WSL 路径可用 `--assets` 指定本地位置。
- 本次尝试 `wsl.exe --status` 在 20 秒内未返回；另一次分发版列表查询也未返回。目前不能验证新的原生运行，未重启 WSL 或中断其他仿真。
- 本次已导出修正资产 L0：1443 个布料顶点、2800 个布料面；兔子 3135 个顶点、6266 个面。两份 OBJ 读回坐标均与源 NPZ 逐元素完全一致。4 项输入完整性测试通过，运行入口与报告脚本通过 Python 语法检查；这些检查不代表原生求解已通过。

## 可执行入口

Windows 先导出当前修正资产的 L0（目标目录必须为空）：

```powershell
.venv/Scripts/python.exe scripts/cipc_export_bunny.py --assets output/bunny_planar_fixed_assets_20261127_v2 --level 0 --output output/cipc_progressive_L0_inputs_20261130
```

WSL 恢复后，在映射的项目目录运行短测：

```bash
python3 scripts/cipc_run_bunny.py --inputs output/cipc_progressive_L0_inputs_20261130 --output output/cipc_progressive_L0_probe_20261130 --steps 2 --threads 8
```

短测通过仅验证初始化和原生求解入口；还必须跑到接触发生后并核查接触、摩擦和应变，才能验收该层 Direct。已有历史 90K 运行不能替代当前修正资产的验证。

## 原生接入位置与实现约束

以下位置已按本地固定版本源码检查：

| 组件 | C-IPC 源码位置 | 需要实现的改动 |
| --- | --- | --- |
| 跨层预测位置 | `Library/FEM/Shell/IMPLICIT_EULER.h` 的 `Xn` / `Xtilde` 构造 | 为 Semi、Full、VelPro 注入预测位置；明确重力由原生 `h² M⁻¹b` 加入一次；保留真实上一步 `Xn` 用于摩擦与速度更新 |
| PSQ 代理弹性能 | `Library/FEM/Shell/INC_POTENTIAL.h` 的能量、梯度、Hessian 三条路径 | 在最细代理上评估膜能/弯曲能，按论文冻结偏移并限制回当前自由度；替换当前层对应弹性项，防止重复计入 |
| PSQ 非线性线搜索 | `Library/FEM/Shell/IMPLICIT_EULER.h` 的 `Line_Search` | 试探位置重新评估所选 PSQ 目标；确保能量、方向与可行域使用一致约定 |
| 接触与应变可行性 | 原生接触集、CCD、`INEXT.h` 和线搜索 | 明确当前层接触、最细代理弹性以及应变限制各自的离散层级，逐项对齐论文后实现 |
| 接受与停止规则 | 原生 Newton 循环及运行日志 | 区分严格收敛与论文允许的粗层预览停止；最细层、Direct 不可将预算耗尽记为完成 |
| 状态交互 | JGSL Python 绑定 / 独立扩展 | 暴露双精度位置、速度、质量和显式预测输入；不能以七位有效数字 OBJ 作为跨层状态交换 |

共用现有的资产、内在映射 U、锚定面与算法公式参考实现。运行时仿真和求解由 C-IPC 承担。修改应放在独立的 C-IPC 扩展源码/构建目录，不覆盖 `/opt/cipc-baseline` 已验证的原版二进制。

## 验收顺序

1. 恢复原生运行，验证当前资产的粗层 Direct：自由落体、固定障碍物、接触阶段、应变、原生收敛日志。
2. 增加双精度状态和预测位置接口；恒速、自由落体及恒等层映射必须退化到原版 Direct，验证重力没有重复加入。
3. 接入 PSQ 代理能量、梯度、Hessian 和线搜索；恒等代理与原生弹性对照，非零法向/切向偏移用数值微分及方向能量检查验证论文采用的冻结导数。
4. 接通两层 Semi、Full、VelPro；包括初始虚拟时间步、边界、跨层质量和安全初始化。仅改变预测位置但仍使用各层独立弹性模型，不算完整 PD / PD++。
5. 扩展多层与论文场景；统一地板、资产、参数及停止规则后再与 libuipc 比较。分别报告物理行为、收敛与耗时，不预设两个后端结果完全相同。

以上是最初的验收计划；2026-12-01 接入进展见文首。完整论文场景和性能仍须按原始论文公式逐项核实，不能直接将 libuipc 的工程修复视为论文要求。
