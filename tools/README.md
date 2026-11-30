# 实验复现

所有命令在仓库根目录执行，需Linux、CUDA及已下载的Qwen3-1.7B。先按[cuda/README.md](../cuda/README.md)构建受限SM89扩展。

```sh
export PYTHONPATH="$PWD/third_party/fa_async_validation:$PWD"
MODEL=/path/to/Qwen3-1.7B
PY=.venv/bin/python
```

## 正确性

```sh
$PY -m unittest discover -s tests -v
$PY tools/validate_bf16_kvcache.py
$PY tools/validate_async_fp8.py
$PY tools/smoke_async_model.py --model "$MODEL" --kv-dtype bf16 --out experiments/results/smoke_bf16.json
$PY tools/smoke_async_model.py --model "$MODEL" --kv-dtype fp8 --out experiments/results/smoke_fp8.json
```

`validate_async_fp8.py`另行执行Flash后端的显式Split-KV及动态Graph检查；默认unittest中的对应后端检查可能跳过。模型smoke只验证运行与有限Logits，不是质量评测。

## 容量与端到端吞吐

原始请求池位于远端 `experiments/results/kvcap_dataset.json`；其SHA256见报告数据摘要。重建时可用下列命令。默认文本来自系统及历史本机语料，其他机器建议重复传入 `--text-source /path/to/corpus.txt` 指定足量UTF-8文件；重建池与历史池不同，不保证复现完全相同数字。

```sh
$PY tools/kvcap_dataset.py --model "$MODEL" --out experiments/results/kvcap_dataset.json
$PY tools/kvcap_sweep.py --model "$MODEL" --lengths 4096 --concurrency 4,5,8,10 --repeats 5 --tag q17_4k --summary experiments/results/q17_4k.json
$PY tools/kvcap_sweep.py --model "$MODEL" --lengths 8192 --concurrency 2,3,4,5 --repeats 3 --tag q17_8k --summary experiments/results/q17_8k.json
```

每轮独立进程、先预热；重复轮在外层，轮内随机打乱配置。默认固定续写128 Token，`--sampling normal`可改用正常采样。已有输出不会覆盖，重新测试请更换tag。吞吐包含整波Prefill、Decode及排队；初始化和预热不计入。

同模型等容量消融使用同一个扫描器：

```sh
$PY tools/kvcap_sweep.py --model "$MODEL" --lengths 4096 --concurrency 8 --caps-bf16 0,40,57,74 --caps-fp8 0,40,57,74,91,108,142 --repeats 3 --tag q17_cap --summary experiments/results/q17_cap.json
$PY tools/kvcap_sweep.py --model "$MODEL" --lengths 8192 --concurrency 5 --caps-bf16 0,72 --caps-fp8 0,72 --repeats 3 --tag q17_cap8k --summary experiments/results/q17_cap8k.json
```

cap=0保留自然容量，正数只限制块数、不扩大显存池。等块数表示等逻辑Token容量，不是等字节数。需要检查实得块数、实际驻留、抢占及Graph计数，不能只比较提交并发。数值cap是本卡历史配置，不是通用推荐值。

## 保留脚本

| 文件 | 用途 |
| --- | --- |
| `patch_flash_attention.py`、`patch_flash_async.py` | 给上游源码加入标量对照与异步FP8后端 |
| `prepare_flash_validation.py` | 生成受限前向构建目录 |
| `export_flash_async_patch.py` | 导出并检查完整补丁 |
| `validate_bf16_kvcache.py`、`validate_async_fp8.py` | 缓存与算子正确性检查 |
| `smoke_async_model.py` | 模型分块、混合、前缀与Graph检查 |
| `bench_async_fp8_decode.py` | A/B/C/D算子对照，排除分配与在线量化耗时 |
| `kvcap_dataset.py`、`kvcap_run.py`、`kvcap_sweep.py` | 请求池、单轮执行、并发/限块扫描 |

报告位于 [docs/fp8_kv_cache_report.md](../docs/fp8_kv_cache_report.md)。探针、绘图、临时分析和旧报告已归档至仓库外；`experiments/`及构建二进制不入库。
