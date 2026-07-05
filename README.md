# MoE Expert Viz

纯 CPU 的 DeepSeek/Qwen MoE 专家路由采集、统计与可视化项目。详细设计见 [方案.md](方案.md)。

## 当前默认配置

- 模型：DeepSeek-V2-Lite-Chat Q2_K GGUF
- 推理：llama.cpp CPU + mmap
- 数据：12 条中英领域冒烟样本
- 输出：JSONL、CSV、PNG、交互 HTML、Streamlit 页面

所有环境、缓存、模型和输出均保存在当前项目目录。由于当前目录位于大小写不敏感的
NTFS，Linux Conda 包无法在这里安全解压，因此实际使用项目内 `.venv/`；这避免了把
Conda 环境移到 WSL 主目录而违背物料约束。

## 一键准备

```bash
make setup
make model
make smoke
```

模型约 6.43GB。下载支持 Hugging Face 缓存和断点恢复。

## 查看结果

```bash
make app
```

浏览器打开 Streamlit 显示的本地地址。离线报告位于：

```text
outputs/smoke/report.html
outputs/smoke/expert_load_heatmap.png
outputs/smoke/domain_expert_heatmap.png
```

## 单独执行

```bash
build/moe-trace \
  --model models/DeepSeek-V2-Lite-Chat-Q2_K.gguf \
  --input datasets/smoke.jsonl \
  --output outputs/smoke/trace.jsonl \
  --threads 6 \
  --max-tokens 128

./.venv/bin/python -m moe_viz.aggregate \
  --trace outputs/smoke/trace.jsonl \
  --output outputs/smoke
```

## 结果解释

“词/领域 ↔ 专家”表示路由统计关联，不表示专家具有固定职责。Q2 量化用于工程验证，正式分析应使用更高精度复验。

## GB10 / DGX Spark

GB10 上推荐使用 Transformers + Qwen3-30B-A3B BF16，直接采集原始 router
logits，并继续使用当前聚合和网页：

```bash
make gb10-setup
make gb10-smoke
make gb10-app
```

网页侧边栏将结果目录改成 `outputs/gb10-qwen3`。模型权重与 Hugging Face
缓存仍保存在项目 `.cache/`。完整迁移说明见
[GB10迁移方案.md](GB10迁移方案.md)。

现有 llama.cpp 采集器也支持 CUDA。GB10 上执行：

```bash
make gb10-llama-build
build-gpu/moe-trace \
  --model models/DeepSeek-V2-Lite-Chat-Q2_K.gguf \
  --input datasets/smoke.jsonl \
  --output outputs/gb10-llama/trace.jsonl \
  --gpu-layers 99 \
  --threads 16 \
  --max-tokens 256
```

## 扩展数据集

项目支持流式扫描公开数据源，并生成 120、1,200、12,000 三个分层且嵌套的样本集：

```bash
make data-setup
make data-scales
```

随后在 GB10 上选择规模：

```bash
make gb10-scale SCALE=s120
make gb10-scale SCALE=s1k
make gb10-scale SCALE=s10k
```

默认不会把海量原始数据装入内存，采样缓存和结果也都在当前项目。数据源、许可、
领域规则和 trace 存储估算见 [数据集扩展方案.md](数据集扩展方案.md)。
