# 原生 C-IPC：兔子与圆形底座 demo

2026-12-02。使用当前层 Hessian 修正后的 CPU 桥接 v2，与历史 GPU 路线分开。
本场景是新设计的演示，不是论文作者场景。仿真及成片状态以输出 manifest 为准。

## 完成结果

两层各100步已完成，200步全部正常原生返回；实际末三次残差全部低于1e-4。
202个保存状态独立静态相交检查通过，最大主拉伸1.05594245 / 1.05560712，
低于1.068。首次接触均为0.16秒，单步Newton最多221 / 123次。
两层代理Hessian调用次数均为0；整次墙钟957.35秒，不构成隔离性能基准。
层间延拓差最大RMS 3.115mm，末帧1.145mm。全轨迹水平坐标绝对值不超过0.54m，
位于物理地板范围内。末帧布料最低点z分别0.000767m / 0.000801m，底座顶面z=-0.0002m。
观察到布料包覆兔子、下摆落到底座上的形态；未宣称1秒末态已经达到静态平衡。
这里是保存状态静态相交检查，并非额外的连续路径CCD认证。

- [影片](../output/cipc_bunny_stage_L01_20261202/film/bunny_drape_720p.mp4)
- [GIF预览](../output/cipc_bunny_stage_L01_20261202/film/bunny_drape.gif)
- [两层同步报告](../output/cipc_bunny_stage_L01_20261202/report/trajectory.gif)
- [数值与几何审计](../output/cipc_bunny_stage_L01_20261202/report/audit.json)

## 场景与输入

资产：`output/cipc_bunny_stage_assets_20261202`。
由 `bunny_planar_fixed_assets_20261127_v2` 复制，所有层布料使用同一刚体变换：
绕 (.18,0,.6) 沿X轴旋转3°，再平移(-.14,0,.02)m。布料约1m见方，
兔子高0.5m。原层级拓扑、内在映射与锚定面保持；L0至L1静止PSQ恢复最大误差1.11e-15m。

新增固定圆柱底座：半径0.65m，顶面z=-0.0002m，底面z=-0.16m，96边。
固定地板为4m×4m，z=-0.161m。底座、兔子、地板为不相交的独立固定碰撞曲面，
统一存入运行器的历史障碍文件名 `bunny.npz`；分件文件供渲染。
两层完整初态（布料、自接触、兔子、底座、地板）均通过IPC Toolkit静态相交检查。
输入来源哈希、变换、分件范围与预检见 `scene.json`。

## 仿真

输出：`output/cipc_bunny_stage_L01_20261202`。
Semi-diagonal，1443→2656顶点，两层各100步，dt=.01秒，真实时段0–1秒。
E=30000Pa、density=200、nu=.3、thickness=.00007m、摩擦=.3、
应变激活1.034/上限1.068、接触激活参数=.001m、Newton容差1e-4。
Newton预算1500，耗尽拒绝；没有额外粗层预览退出，也不放宽最细层停止标准。
当前层原生Hessian、完整PSQ试探能量、冻结偏移梯度，原生C-IPC接触和CCD。

WSL项目目录中：

```sh
python3 scripts/cipc_run_pd.py --assets output/cipc_bunny_stage_assets_20261202 --output output/NEW_STAGE_RUN --method semi --levels 2 --steps 100 --threads 4 --max-newton 1500
```

Windows项目目录中生成资产、检查和成片：

```powershell
.venv/Scripts/python.exe scripts/prepare_cipc_bunny_stage.py --source output/bunny_planar_fixed_assets_20261127_v2 --output output/NEW_STAGE_ASSETS
.venv/Scripts/python.exe scripts/cipc_report_pd.py output/cipc_bunny_stage_L01_20261202 --assets output/cipc_bunny_stage_assets_20261202 --frames 51
.venv/Scripts/python.exe scripts/render_cipc_bunny_stage.py --run output/cipc_bunny_stage_L01_20261202 --assets output/cipc_bunny_stage_assets_20261202
```

## 成片设计

1280×720、30fps。初态定格1秒，完整轨迹0.1倍慢放10秒，末帧定格环绕3秒，
两层同步0.2倍慢放5秒，共19秒。末帧环绕只移动相机，不表示物理状态继续推进或已达到静态平衡。
暖橙色布料、浅色兔子、深色底座和柔光投影。仅平滑着色法线，不平滑布料几何，
不插值时间状态；使用原始接受帧。背景地板视觉上延伸至碰撞边界之外，实际布料运动
保持在原4m×4m碰撞地板内部。阴影偏移4mm仅用于减少自阴影条纹，不改变接触几何。

成片要求完整仿真且保存帧几何审计通过，不能将未完成前缀作为完整影片输出。
`--preview`只允许检查当前接受帧的构图，图中标明仿真尚未完成。
