# Decode 优先调度

每轮调度先选 Decode，再使用剩余的 Token 和请求数预算执行 Prefill。
两个阶段分别调用模型，既不混合前向，也不合并采样结果。

- 扫描整个运行队列选择 Decode，队列前面的分块 Prefill 不会先消耗预算。
- Decode 缺少 KV 块时先抢占未完成的 Prefill，再考虑未选中的 Decode；已选中的请求不会被抢占。
- Decode 独立走 `prepare_decode`，在未设置 `enforce_eager`、批次不超过捕获范围时回放 CUDA Graph。
- Decode 完成采样、更新状态并释放结束请求的 KV 块后，`step()` 立即返回。
- 下一次 `step()` 用本轮剩余预算处理运行中的分块 Prefill，再按等待队列顺序接纳新请求。
- 完成 Prefill 并采样首个输出 Token 后，请求才转为 Decode；只剩一个输入 Token 的 Prefill 仍使用 Prefill 前向。
- 本轮没有 Prefill 可执行时，直接开始下一轮，不产生空模型调用。

`step()` 的返回格式仍为 `(outputs, num_tokens_prefill, num_tokens_decode)`。
一次调用只执行一个阶段，因此两个计数至多一个非零。`outputs` 仍只包含已结束请求的完整输出；
本次改动没有增加逐 Token 流式接口。调用方需要持续调用到 `is_finished()` 为真；
`generate()` 已遵循该方式，其返回格式保持不变。

`max_num_batched_tokens` 与 `max_num_seqs` 是一轮两个阶段共享的预算。
Decode 自身超过预算时，按运行队列顺序选择；Decode 用尽预算时本轮不执行 Prefill。
因此这是严格 Decode 优先策略，不保证持续满载的 Decode 下 Prefill 的等待时间。
CUDA 上正在运行的 Prefill 不会被中断，新的 Decode 仍可能等待前一个 Prefill 阶段结束。
拆开前向会增加启动次数，吞吐量与延迟的实际变化需要 GPU 实测。

KV 管理器仍在接纳请求时预留完整输入的块。等待队首无法容纳时保持原有队首阻塞行为；
若整个调度器没有任何可执行请求且仍有未完成请求，会明确报告 KV 容量不足。

## 验证

CPU 回归测试使用真实的调度器、Sequence 和 KV 块管理器，模型执行使用替身。
CUDA 专属方法从源码加载，使用替身检查 Graph 路径选择、捕获范围和单 Token Prefill 路径。
这些检查不等同于 GPU 数值正确性、CUDA Graph 实际回放或 Tensor Parallel 通信验证。

```bash
python -m pip install pytest numpy xxhash
python -m pytest tests/test_scheduler.py -q
```

GPU 环境建议同时验证 `enforce_eager=True/False`，以及 `tensor_parallel_size=1/2`：
用混合长短输入和较小 `max_num_batched_tokens` 触发分块 Prefill，确认每次 `step()` 的两个计数
至多一个非零、所有请求都结束，并用固定输出长度比较总耗时与逐次 `step()` 延迟。
另外使用较小 KV 容量触发抢占、重复前缀验证 Prefix Cache，并用 Nsight 检查 Decode Graph 回放。
