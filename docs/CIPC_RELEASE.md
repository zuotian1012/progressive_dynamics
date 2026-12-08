# C-IPC 分支：构建、运行与验证

此分支以 main 的发布历史为基础，同步 2026-12-08 工作区的原生 C-IPC CPU 复现。原 libuipc 后端仍可使用原构建入口。

## 已包含的内容

- `native/cipc/pd_hooks.h`、独立 CMake 和上游 SHA256 清单。
- `scripts/cipc_prepare_pd.py` / `cipc_build_pd.py`：生成与编译独立桥接；当前层原生投影 Hessian 不被细层限制矩阵替换。
- PSQ 代理、Semi / Full / VelPro、粗层预览标记、精确移动 DBC 变体、输入及父轨迹校验、场景生成与报告脚本。
- 平面 intrinsic 层级的物理坐标重建、边界保持和越界查询检查。发布路径仍使用 `third_party/` 和 `build/intrinsic/`。
- `external/Codim-IPC-main/` 中 140 个固定上游文件及 LICENSE / README。此目录是 `.gitignore` 排除 external 的有意例外；跟踪文件保持原始字节以验证哈希。

## Python 回归

Windows / Python 3.11，从仓库根目录执行：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-progressive.txt
.venv/Scripts/python.exe -m unittest discover -s tests -p "test_cipc*.py" -v
```

部分渲染脚本另需 `numba`、`imageio`、`imageio-ffmpeg`，它们不是核心桥接测试的前置条件。

## 原生 CPU 构建（Ubuntu 22.04 / WSL2）

Windows Python 不能加载 Linux 的 JGSL `.so`。以下全部在 Ubuntu shell 的仓库根目录运行。构建要求支持 AVX2/FMA/BMI2 的 x86-64 CPU。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake curl python3-dev python3-venv   pybind11-dev libeigen3-dev libboost-dev freeglut3-dev libsuitesparse-dev libopenblas-dev
python3 -m venv .venv-cipc
source .venv-cipc/bin/activate
python -m pip install numpy==1.26.4 scipy==1.14.1 matplotlib==3.9.2 Pillow threadpoolctl
python scripts/cipc_prepare_build.py --project "$PWD" --base "$PWD/build/cipc-baseline"
python scripts/cipc_build_pd.py --source "$PWD/build/cipc-pd/source"   --build "$PWD/build/cipc-pd/build" --deps "$PWD/build/cipc-baseline/deps"
python scripts/cipc_validate_pd.py --source "$PWD/build/cipc-pd/source"   --build "$PWD/build/cipc-pd/build" --output "$PWD/output/cipc-release-validation"
```

依赖准备需要联网访问 GitHub。Kokkos、Cabana、AMGCL 固定到已记录提交，避免重新获取 master 造成版本漂移。构建单线程、默认 O1；完整编译会耗时。准备器拒绝覆盖不匹配的源码，验证输出应使用新目录。不要同时运行多个进程写同一个构建目录。

`cipc_validate_pd.py` 自行生成小型三层输入，执行 Direct/恒等代理、三种更新、非平面固定点和真实接触回归，不需要兔子或衬衫模型。正式场景运行使用 `cipc_run_pd.py --assets ... --output ... --method velpro --levels ... --steps ... --source ... --build ...`；具体场景参数见各 CIPC 文档。历史启动脚本中 `/opt/`、`/mnt/c/` 或 `output/` 路径需要按新机器调整。

## 发布验证与数据范围

此次发布执行的检查记录于 `release/cipc_validation.json`。历史原生编译、长时场景、几何审计的结论见 `CIPC_PROGRESSIVE.md` 等文档；此次没有重新编译 Linux JGSL 或重跑完整长时仿真。

不包含大型实验输入、运行环境、构建产物、轨迹或视频。历史文档中 `../output/` 链接指向原工作区，不是仓库内已发布资产；相关数据应由运行脚本重新生成或另行提供。旧投影细层 Hessian 结果、提前终止及 provisional 记录保留原有限制，不应作为当前实现的全量验证。
