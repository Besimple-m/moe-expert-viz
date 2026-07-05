# Sampled dataset scales

运行 `make data-scales` 后生成：

- `s120/`：约 120 条
- `s1k/`：约 1,200 条
- `s10k/`：约 12,000 条

三个集合按确定性优先级嵌套，较小集合是较大候选序列的前缀。每个目录包含若干
`part-*.jsonl` 和记录来源、许可及领域数量的 `manifest.json`。

生成文件不提交到版本控制。
