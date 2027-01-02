# AI超表面结构色智能设计系统

[![CI](https://github.com/qiaoanqi/metasurface-web/actions/workflows/web.yml/badge.svg)](https://github.com/qiaoanqi/metasurface-web/actions/workflows/web.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

面向竞赛展示的超表面结构色设计与可视化工作台（Streamlit + ONNX Runtime）。当前主线是单柱参数探索、光谱/色度表达、已审核 TiO₂/SiO₂/air 参考复核和结果导出；其他结构与材料路线按交互页的来源标注运行。

> **English summary:** An interactive Streamlit workbench for structural-color metasurface design, spectrum/CIE colorimetry visualization, ONNX surrogate-assisted inverse search, and audited TiO₂/SiO₂/air reference lookup. Research training/orchestration scripts remain in the repo separately from the lightweight competition web runtime (`requirements-web.txt`).

## 界面预览

![AI超表面结构色智能设计系统界面预览（历史界面示意）](competition/website展示页_校赛副本/images/system-screenshot.png)

*注：上图为仓库内静态展示页保存的历史界面示意；最新浅色工作台（v6）请下载下方 Release 离线包或在本地启动 `app.py` 体验。*

## 当前入口

- 本机交互台：<http://127.0.0.1:8512/>
- 公网地址待重新核验。v6 浅色工作台可从下方离线包启动。
- GitHub 代码仓库：<https://github.com/qiaoanqi/metasurface-web>
- 系统文档与资源索引：[competition/13_公开资源索引.md](competition/13_公开资源索引.md)
- 最新离线包（v6.0.0）：<https://github.com/qiaoanqi/metasurface-web/releases/download/competition-web-v6.0.0/ai_metasurface_web_bundle_v6.zip>

新版展示页使用同源 `/app/`，本机预览使用 8512 端口。公开仓库仅保留 Web 运行时、竞赛展示页、脱敏说明与可复现验证脚本；未发表论文草稿、答辩 PPT 及内部交接文档已移至仓库外私有备份。

---

## 功能概览

| 模块 | 功能 |
| --- | --- |
| 🎨 实时预览 | 纳米柱参数 → 反射光谱 → sRGB 颜色，按当前路线更新 |
| 🔍 逆设计 | 目标颜色 → 当前搜索返回的候选参数（网格搜索 / RL / 梯度路线） |
| 🖼 图案生成 | 上传图片 → 逐像素匹配纳米柱 → 超表面阵列可视化 |
| 🗺 色域映射 | CIE 1931 色度图上叠加 sRGB 色域、材料色域边界对比 |
| 📊 光谱分析 | 反射光谱曲线、入射角扫描、偏振对比 |
| 🧭 路由提示 | 按结构、材料、衬底和入射条件提示当前可用路线 |
| 🔬 远场传播 | 角谱理论 + NA 锥积分，模拟人眼/显微镜观察效果 |
| 📦 数据导出 | 光谱 CSV、色板 PNG、逆设计结果 JSON 一键下载 |

**路线范围：** 单柱是当前比赛主线；双柱、FP 腔、多材料和远场功能按界面显示的模型状态运行。  
**结果边界：** 颜色与光谱属于当前路线内的候选表达，不直接等同于实验测量或全域物理精度。

---

## 快速开始

### 环境要求

- Python 3.10+（CI 覆盖 Python 3.10 与 3.13）
- Windows / Linux / macOS

### 启动竞赛交互台

```bash
python -m pip install -r requirements-web.txt
python scripts/restore_web_assets.py
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8512
```

浏览器打开 `http://127.0.0.1:8512/`。Windows、Linux 和 macOS 的完整说明见 [competition/11_本地离线演示说明.md](competition/11_本地离线演示说明.md)。

### 运行检查与测试

Web 运行依赖安装后，运行测试时加装 `pytest`，运行静态检查时加装 `ruff`。

```bash
python -m pip install "pytest>=8,<10" "ruff>=0.12,<1"
pytest -q tests/test_competition_local_release.py
python scripts/audit_ui_architecture.py
python scripts/verify_ui_release.py --root .
ruff check
```

科学回归测试包含 RCWA 求解检查，运行该测试时另装 `grcwa`。启动竞赛交互台所需的依赖见 `requirements-web.txt`。

```bash
python -m pip install grcwa==0.1.2
pytest -q tests/test_science_web_v2.py
```

---

## 目录导航

### Web 交互与竞赛运行时（核心部署路径）

```text
├── app.py                              # Streamlit 交互入口
├── preview_panel.py                    # 结构示意与光谱预览组件
├── engine.py / ml_module.py            # 前向路线与代理模型
├── color_utils.py / fp_cavity.py       # 色度转换 / FP 腔 TMM / 辅助计算
├── ui_*.py                             # 路由、快照、CIE、资源与导出契约模块
├── competition/                        # 脱敏说明、参考库与展示页
├── competition/website展示页_校赛副本/ # 网站式静态展示页
├── deployment/                         # ECS、Nginx 和 systemd 部署文件
├── scripts/build_web_deployment_bundle.py
├── scripts/restore_web_assets.py
├── scripts/smoke_web_bundle.py
└── requirements-web.txt                # 竞赛运行时依赖（不含 PyTorch）
```

### 科研与离线验证脚本（非 Web 部署依赖）

```text
├── rcwa_batch.py / train_rcwa*.py      # RCWA 批量生成与代理训练
├── torch_model.py / closed_loop_validate.py
├── pipeline_supervisor.py / pipeline_policy.json
├── scripts/                            # 收敛、跨求解器与发布审计脚本
├── tests/                              # 单元、契约与 Streamlit AppTest 测试
└── requirements.txt                    # 完整科研/训练依赖
```

---

## 运行边界

竞赛包默认关闭外部大模型功能，不需要 API 密钥。页面中的代理预测、解析路线和参考复核会分别标注来源；参考库只对已收录整数几何做精确命中，不做最近邻或插值。

---

## 云端部署与本地打包

`scripts/restore_web_assets.py` 会按 `protocols/web_assets_v1.json` 校验并恢复公共资产（当前从已锁定 SHA-256 的 `competition-web-v1.0.0` 发布包拉取，亦可通过 `--zip <ZIP路径>` 指定本地压缩包）。

本地打包与冒烟检查：

```bash
python scripts/build_web_deployment_bundle.py
python scripts/smoke_web_bundle.py dist/ai_metasurface_web_bundle_v1.zip --exercise-assets
```

> 说明：`build_web_deployment_bundle.py` 当前默认生成 `dist/ai_metasurface_web_bundle_v1.zip`（计划在后续 PR 中参数化 `--version` 与 Release tag 对齐）；面向用户下载的最新预打包离线包为 GitHub Release `competition-web-v6.0.0` 中的 `ai_metasurface_web_bundle_v6.zip`。

科研依赖见 `requirements.txt`。历史代理的训练来源和收敛尚待复核；旧论文复现指南仅保留历史版本口径。新版生成数据须另存且携带求解器版本，旧池不能直接输入新版训练过程。网格搜索使用历史 ONNX 代理，梯度搜索另需 PyTorch，图案及其他辅助路线仍按各自近似计算。

部署、更新和回滚命令见 [deployment/DEPLOY_TO_ECS.md](deployment/DEPLOY_TO_ECS.md)。

---

## 技术栈

| 层次 | 技术 |
| --- | --- |
| 物理引擎 | Lorentz/Fano 共振 · CCM 耦合补偿 · 米氏散射 · FP 腔 TMM · 角谱远场传播 |
| ML 加速 | ResMLP · ONNX Runtime · 运行时间随设备与路线变化 |
| 逆设计 | 网格搜索 · Q-Learning RL · PyTorch 梯度优化 |
| 色度学 | CIE 1931 2° 标准观察者 · D65 标准照明体 · 380–780 nm（5 nm 步长）· CIEDE2000 · sRGB · ConvexHull 色域 |
| 前端 | Streamlit · Matplotlib · 内联 SVG 结构示意 |
| 部署 | ONNX Runtime · Nginx + systemd + Streamlit |

---

## 发布资源与许可证

- 资源索引：[competition/13_公开资源索引.md](competition/13_公开资源索引.md)
- 本地交付清单：[competition/12_校赛本地交付清单.md](competition/12_校赛本地交付清单.md)
- ECS 部署说明：[deployment/README.md](deployment/README.md)
- 离线包：<https://github.com/qiaoanqi/metasurface-web/releases/tag/competition-web-v6.0.0>
- 许可证：本项目采用 [MIT License](LICENSE) 开源。

公网可访问只表示竞赛展示服务正常，不代表科研控制面或实验验证已经完成。
