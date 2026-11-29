# Decode 优先调度

每轮调度先选 Decode，再使用剩余的 Token 和请求数预算执行 Prefill。
一次 `step()` 执行完整调度轮：Decode 和 Prefill 分别调用模型、分别采样与更新状态，
最后合并已结束请求的结果返回。两类请求不会混入同一次模型前向。

- 扫描整个运行队列选择 Decode，队列前面的分块 Prefill 不会先消耗预算。
- Decode 缺少 KV 块时先抢占未完成的 Prefill，再考虑未选中的 Decode；已选中的请求不会被抢占。
- Decode 独立走 `prepare_decode`，在未设置 `enforce_eager`、批次不超过捕获范围时回放 CUDA Graph。
- Decode 完成采样、更新状态并释放结束请求的 KV 块后，在同一次 `step()` 内继续调度 Prefill。
- Prefill 使用本轮剩余预算，先处理运行中的分块 Prefill，再按等待队列顺序接纳新请求，模型前向使用 eager。
- 完成 Prefill 并采样首个输出 Token 后，请求才转为 Decode；只剩一个输入 Token 的 Prefill 仍使用 Prefill 前向。
- 本轮没有 Prefill 可执行时直接返回，不产生空模型调用；下一次 `step()` 开始新一轮。
- 本轮刚完成 Prefill 的请求最早在下一轮进入 Decode，每个请求在一轮中最多执行一次。

`step()` 的返回格式仍为 `(outputs, num_tokens_prefill, num_tokens_decode)`。
两个计数分别累计本轮两个阶段实际执行的 Token 数，可以同时非零。
`outputs` 包含本轮两个阶段中已结束请求的完整输出，按 Decode 阶段、Prefill 阶段顺序合并。
Decode 结果在 Prefill 完成后统一返回；本次改动没有增加逐 Token 流式接口。
调用方需要持续调用到 `is_finished()` 为真；
`generate()` 已遵循该方式，其返回格式保持不变。

内部 `Scheduler.schedule()` 改为迭代器，每轮最多依次产出一个纯 Decode 批次和一个纯 Prefill 批次。
调用方必须执行并 `postprocess` 当前批次后再获取下一批次，不能用 `list(schedule())` 提前调度两阶段。
剩余预算保存在本轮迭代器中，不再跨 `step()` 保存。

`max_num_batched_tokens` 与 `max_num_seqs` 是一轮两个阶段共享的预算。
Decode 自身超过预算时，按运行队列顺序选择；Decode 用尽预算时本轮不执行 Prefill。
因此这是严格 Decode 优先策略，不保证持续满载的 Decode 下 Prefill 的等待时间。
CUDA 上正在运行的 Prefill 不会被中断，新的 Decode 仍可能等待前一个 Prefill 阶段结束。
同一个 `step()` 仍包含至多两次模型前向；合并外层调用只减少部分循环和统计开销，
没有消除两次前向、输入准备和采样的成本，也没有限制 Prefill 的执行时长。
`enforce_eager=True` 时 Decode 同样使用 eager，无法获得 Graph 回放收益。
吞吐量与延迟的实际变化需要 GPU 实测。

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
用混合长短输入和较小 `max_num_batched_tokens` 触发分块 Prefill，确认同一个 `step()` 内
Decode 在 Prefill 前执行、每次模型调用只包含同类请求、两阶段合计不超过预算、所有请求都结束，
并用固定输出长度比较总耗时与逐次 `step()` 延迟。
另外使用较小 KV 容量触发抢占、重复前缀验证 Prefix Cache，并用 Nsight 检查 Decode Graph 回放。
