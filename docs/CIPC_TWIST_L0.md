# C-IPC PD 布条扭转：最粗层预览

> 本文记录原版 1 m × 0.3 m 的完成结果。2026-12-05 默认宽度已改为 0.7 m，见 [宽布三层规划](CIPC_TWIST_WIDE.md)。

本实验只运行 L0。求解网格为 533 顶点、960 三角形，弹性代理为三层嵌套平面层级的最细网格（7,889 顶点）。这不是恒等代理的单层 Direct，也不包含 GPU 对照和细层动力学结果。

## 场景

- 平面静止构形：1.0 m × 0.30 m；长轴为 x。
- 左右端各 0.025 m 的条带为运动 Dirichlet 区域，共 52 个受约束顶点。
- 两端绕 x 轴分别旋转 −θ/2 和 +θ/2，θ 是累计相对转角。
- 0–1 s：夹持中心间距从 0.975 m 缩短到 0.780 m。
- 1–5 s：相对转角从 0 增至 720°；5–7 s 保持。
- 7–11 s：解扭回到 0°；11–12 s 保持。端距保持缩短状态。
- 各动作使用五次 smoothstep。初始自由顶点有最大约 0.115 mm 的光滑离面扰动，静止构形保持平面，初速度为零。
- 重力 0，自摩擦 0，自碰撞开启，无地面或实体夹爪。
- 沿用幕布材料：密度 200 kg/m³、Young 30,000 Pa、Poisson 0.3、厚度 0.0002 m。
- 主拉伸上限 1.10、激活阈值 1.05、接触距离参数 0.001 m。
- dt=0.01 s，1,200 步，PNTol=1e-4，Newton 预算 1,500。

## 入口

WSL Ubuntu-22.04 中运行（项目目录下）：

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 scripts/cipc_run_twist.py --output output/NEW_TWIST_L0 --base 40 --width 0.3
```

输出目录必须不存在。使用 `/opt/cipc-pd-hessian-v2` 的已核验原生桥接，不改动已有构建。默认只运行 L0；首层预测为隐式 Euler 的惯性预测，保留细层代理能量及当前层原生投影 Hessian。

Windows 中检查并渲染：

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_cipc_twist.py -v
.venv/Scripts/python.exe scripts/cipc_report_twist.py output/NEW_TWIST_L0 --film
```

`run.json` 记录运行参数、二进制及源文件哈希、逐步实际残差、夹持误差、迭代次数及时间；`L0/positions.npy` 为双精度轨迹。`audit.json` 检查所有保存状态的静态自交、主拉伸、三角形面积和夹持目标误差。静态检查不等同于步间连续碰撞认证。

动画使用保存的 L0 原始网格，不做几何平滑。灰色是实际约束区，金色中线帮助观察扭转，平滑法线仅用于着色。MP4 是 24 fps，选取最近的保存状态，未插值仿真位置。

## 当前运行

输出：`output/cipc_twist_L0_v3_20261204`。早期目录 `cipc_twist_L0_20261204` 留作初始化失败记录：矩形网格重心权重的浮点误差导致嵌套面识别失败，未开始仿真。已通过对精确嵌套网格坐标进行舍入修复，并增加映射和刚体夹持的回归检查。

完整运行的结果见同目录 `audit.json` 和 `film/twist_L0.mp4`。

第二次运行 v2 在第 372 步被脚本从幕布继承的 0.01 mm 夹持误差阈值终止（误差 0.0282 mm，原生实际残差达标）。v3 将夹持验收阈值明确设为原设计的 0.1 mm；材料、动作、dt、求解容差未改动。v2 的前 371 步轨迹及原 runner_snapshot.py 保留。

## 完成结果

v3 已完成 12 秒、1,200 步；CPU 墙钟约 629.6 秒（单次预览运行，不作性能比较）。1,201 个保存状态未检出静态自交；最大主拉伸 1.0789782（7.90%），低于 1.10 上限；夹持误差峰值 0.02821 mm，低于 0.1 mm 阈值。所有步骤的末三次实际残差均低于 1e-4，已逐步核对原始残差与 Newton 计数日志；最多 57 次 Newton 迭代，原生日志峰值接触数 251。代理 Hessian 调用数为 0。

动画可见中段形成明显绞绕；解扭后保持缩短端距，仍保留压缩褶皱，因此不要求恢复平面。此结果只验证当前 C-IPC 最粗层预览，尚未比较 GPU、细层轨迹、Direct 或独立连续 CCD。

[完整 MP4](../output/cipc_twist_L0_v3_20261204/film/twist_L0.mp4) · [GIF](../output/cipc_twist_L0_v3_20261204/film/twist_L0.gif) · [关键帧](../output/cipc_twist_L0_v3_20261204/film/contact_sheet.png) · [检查结果](../output/cipc_twist_L0_v3_20261204/audit.json)
