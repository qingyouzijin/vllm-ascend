# Qwen3.5 DFlash 在 Ascend 310P 上的版本对比与修复总结

## 1. 结论摘要

当前版本已经不是对初始适配分支的简单安装，而是在初始 DFlash
适配基础上完成了三组关键正确性修复：

1. 补齐 310P 上无法使用 Triton 时的 DFlash 输入展开路径，引入
   `CopyAndExpandDflashInputs` AscendC 自定义算子。
2. 修正 `CausalConv1dV310` 和 `RecurrentGatedDeltaRuleV310`
   的状态选择、UB 缓冲区重叠及流水线同步问题，并将 DFlash 的
   K 上限扩展到 15。
3. 修正 Qwen3.5-9B DFlash 混合 KV cache 中 64/128 两种物理
   block size 共存时的 slot mapping。该问题是修复前接受率在后半段
   快速跌至接近 0 的主要原因。

修复后，310P 上 K=15 的逐位置接受率由：

```text
68.37, 43.04, 24.33, 13.21, 7.72, 3.68, 1.97,
0.68, 0.48, 0.36, 0.23, 0.23, 0.16, 0.16, 0.16
```

恢复为单并发：

```text
88.68, 76.13, 66.78, 57.34, 49.88, 41.92, 37.65,
32.57, 28.38, 24.12, 20.67, 17.23, 15.34, 13.37, 11.24
```

该曲线已接近此前 910B 的参考结果：

```text
90, 80, 69, 62, 55, 48, 42, 37, 32, 27, 23, 19, 16, 13, 11
```

因此，当前结果表明 DFlash 的主要计算和状态提交路径已经正确；
310P 与 910B 之间仍有少量差距，但不再表现为结构性错误。

## 2. 对比口径

本次对比使用三个代码点：

| 角色 | 提交 | 说明 |
| --- | --- | --- |
| 官方基线 | `5f6faa0c` | vLLM Ascend `v0.22.1rc1` |
| 初始 DFlash 适配 | `a1847d1c` | Popeyesxs 的 `feat/310p-dflash-model-adaptation` 分支顶端 |
| 当前修正版 | `5ed7e89d` | 本机 `fix/310p-dflash-async` 分支 |

初始适配分支并非直接从 `5f6faa0c` 拉出，它包含更晚的上游提交。
为了避免把上游版本漂移误认为 DFlash 改动，初始适配本身按
`2ee50f38..a1847d1c` 这组连续的 9 个提交统计；当前修正版则按
`5f6faa0c..5ed7e89d` 统计。

初始适配共修改 32 个文件，约新增 2804 行；当前修正版相对官方
基线共修改 48 个文件，约新增 3965 行。数字只能表示规模，
不能直接用来判断功能多寡，因为两条分支的上游基线不同。

## 3. 版本演进

当前分支在官方基线上包含四个功能提交：

| 提交 | 主要内容 |
| --- | --- |
| `0bacc1f9` | 移植并适配 310P DFlash 主流程和自定义输入展开算子 |
| `fc6ed2d8` | 修复 CausalConv/GDN 算子正确性并支持 K=15 |
| `91b92a2e` | 将异步投机解码的位置和 slot 修正保留在 NPU |
| `5ed7e89d` | 修复混合 KV cache 的逐层 slot mapping；原调试快照同时加入诊断日志 |

初始分支已具备 DFlash 的框架、输入展开、上下文 KV 预计算、
非因果 SplitFuse attention、rejection sampler 和 310P patch 接入；
当前版本保留这些能力，并对真实 Qwen3.5-9B 权重运行时暴露出的
状态和 cache 布局问题进行了修正。

## 4. 当前 DFlash 数据路径

```text
Target 模型输出辅助 hidden states
        |
        v
CopyAndExpandDflashInputs
  - 拼接 context token 与并行 mask token
  - 生成 query/context positions
  - 生成基础 slot mapping
        |
        v
DFlash draft 首轮
  - 预计算并写入 target context K/V
  - 每个 draft layer 使用自己的物理 block size
  - 非因果 SplitFuse attention 并行预测 K 个 token
        |
        v
Target verification
  - 一次验证 K 个 draft token 和 1 个 bonus token
        |
        v
Rejection sampler
  - 计算 accepted_count
  - 生成最终输出 token
        |
        v
NPU 侧消费 accepted_count
  - 修正 num_computed_tokens
  - 重新生成 positions
  - 重新生成 slot_mapping
  - CausalConv/GDN 提交被接受位置对应的 state
```

这里的核心原则是：调度器可以乐观推进，但在真正使用 KV cache
和递归状态前，必须用上一步的 `accepted_count` 在 NPU 上纠正
token 计数、位置和 slot。不能先用 CPU 上的乐观长度生成 slot，
再仅修正递归状态。

## 5. 算子级改动

### 5.1 新增 `CopyAndExpandDflashInputs`

位置：

```text
csrc/moe/copy_and_expand_dflash_inputs/
```

这是初始适配引入、当前版本保留的 310P AscendC 自定义算子，
用于替换 310P 不可用的 Triton
`copy_and_expand_dflash_and_dspark_inputs_kernel_single_grid`。

主要输入：

- 下一枚 target token。
- target positions。
- context slot mapping。
- `query_start_loc`、`seq_lens` 和 block table。
- 上一步 rejected token 数。
- `block_size`、每请求 query 数、K 值等属性。

主要输出：

- 展开后的 input IDs。
- query positions 和 query slot mapping。
- context positions 和 context slot mapping。
- draft 采样位置索引。

算子在单个 AICore 上完成 context 拷贝和并行 query 构造，并处理：

- 下一枚 target token 加 K 个并行 mask token 的布局。
- rejected token 数的边界裁剪。
- 空 context，避免负下标读取。
- 32 字节对齐的 GM/UB 数据搬运。
- 310P 上标量读取和 UB staging 的限制。

当前版本没有再次重写该算子的核心算法。接受率问题的最终根因
也不在该算子生成的 token 拼接顺序，而在它只生成了一套全局
slot mapping，无法表达后续混合 KV cache 的逐层物理布局。

### 5.2 修改 `CausalConv1dV310`

位置：

```text
csrc/moe/causal_conv1d_v310/
```

当前版本对该算子做了两项正确性修复。

第一，投机解码状态按实际接受数选择。算子读取设备侧
`numAcceptedTokens`，计算：

```text
state_token_offset = clamp(accepted_count - 1)
```

随后从这个位置初始化卷积 ring buffer，并写回对应的最终状态。
因此 draft 中被拒绝 token 的卷积状态不会污染下一步。

第二，修复 FP16 权重和 bias 的 UB 缓冲区重叠。旧实现把 FP16
staging 区放在 `calcBuf` 中，而 Cast 的 FP32 目标也位于同一缓冲区；
在 4096 元素 tile 下两者发生重叠，导致短 prefill 使用损坏的卷积
权重。当前实现改用独立 `inBuf` staging，并补齐 MTE2/V 事件同步。

### 5.3 修改 `RecurrentGatedDeltaRuleV310`

位置：

```text
csrc/attention/recurrent_gated_delta_rule_v310/
```

主要修改：

- `MAX_MTP` 从 8 提高到 16。DFlash K=15 时，target verification
  还包含 1 个 bonus token，因此递归序列窗口实际需要 16。
- 增加编译期断言，避免以后把窗口错误缩回。
- gamma/beta 在 vector pipe 产生、随后由 scalar `GetValue` 消费，
  增加 `V -> S` 同步，防止读取尚未完成的结果。
- state 写回前增加 `PIPE_MTE3` barrier。
- 每个 V tile 完成后增加 `MTE3 -> S` drain，确保最后一次 GM state
  写入在 kernel 返回前可见。
- 取消容易产生覆盖竞态的下一 tile 提前预取，改成当前 tile
  同步预取、加载和计算。

这些改动解决了数值表面正常但递归 state 偶发滞后或被覆盖的问题。

### 5.4 SplitFuse attention 与 mask

相关位置：

```text
vllm_ascend/_310p/attention/attention_mask.py
vllm_ascend/_310p/attention/attention_v1.py
vllm_ascend/_310p/attention/metadata_builder.py
```

初始适配增加了 DFlash draft 首轮所需的非因果 SplitFuse attention
路径，并修正 310P 的 attention mask 和 metadata 构建方式。当前
版本继续使用该路径：

- draft 并行位置之间使用非因果 attention。
- 对 310P compressed/non-compressed mask 分别构造正确形状。
- 显式维护 `query_start_loc`、`seq_lens`、block table 和 slot mapping。

这里调用的是现有 NPU SplitFuse attention 算子，主要修改在调用参数、
mask 和元数据，不是新增一个 attention C++ 算子。

### 5.5 RoPE 与 context KV 预计算

相关位置：

```text
vllm_ascend/_310p/ops/rotary_embedding.py
vllm_ascend/_310p/spec_decode/dflash_model_310.py
```

初始通用路径把所有 draft layer 的 K 拼成一个大张量后统一做 RoPE，
会超过 310P 的 cos/sin capacity，并且 drafting 标志未正确刷新。
310P 适配改为逐层完成：

1. 对 target auxiliary hidden states 做融合 KV projection。
2. 每层独立执行 K norm。
3. 每层独立执行 RoPE。
4. 将该层 K/V 写入对应的 draft KV cache。

当前版本进一步让每层写 cache 时使用该层自己的 slot mapping。

### 5.6 Rejection sampler

相关位置：

```text
vllm_ascend/_310p/sample/rejection_sampler.py
vllm_ascend/sample/rejection_sampler.py
```

初始适配为 310P 提供 PyTorch rejection sampler 回退路径，避开
不支持的 Triton 实现。当前正式版本保留 target/draft token ID
映射，但不再打印 accepted count、draft token、target token 和
输出 token 的 tensor 调试信息。

Rejection sampler 本身没有被证明是接受率陡降的根因。修复前它
正确报告了错误 draft cache 路径产生的低接受率。

## 6. 混合 KV cache slot mapping 修复

这是当前版本相对初始适配最重要的新增修复。

Qwen3.5-9B DFlash 的 draft 层不是统一的物理 cache block size：

- 前 4 层使用 64。
- 后 2 层使用 128。

逻辑 cache spec 的 block size 还可能显示为 640，它会在 310P NZ
布局分配时拆成 kernel 使用的物理 sub-block。初始实现只读取第一层，
得到 64，然后把同一套 slot mapping 复用于全部 6 层。

对 block size 为 128 的后两层，这会把绝对 token position 映射到
错误的物理块和偏移。SplitFuse 读取到空块或错误 K/V 后，draft
前几个位置尚可能偶然匹配，越往后误差越强，因此形成了“前半段
尚可、后半段陡降到接近 0”的特征曲线。

当前修复：

1. 从每个 attention layer 的真实 `kv_cache.shape[-2]` 读取物理
   block size。
2. 对每一种 block size 分别计算 query 和 context slot mapping。
3. 按 layer 保存对应的 slot tensor。
4. 首轮 attention metadata 按 layer 构建，具有相同布局的层复用
   metadata。
5. context KV 预计算写入时也按 layer 选择 slot mapping。

slot 计算公式保持为：

```text
logical_block = position // physical_block_size
physical_block = block_table[request_id, logical_block]
slot = physical_block * physical_block_size
       + position % physical_block_size
```

修复后 K=15 的完整接受率曲线恢复，说明 context KV 写入和 draft
attention 读取已使用同一物理地址语义。

## 7. 异步调度路径和 `platform.py`

`vllm_ascend/platform.py` 的改动不是冗余的模型逻辑，而是能力门控。

最初为了保证正确性，310P DFlash 只要开启 async scheduling 就会
在平台层被强制关闭。后续当前版本实现了单 rank 下的 NPU 侧元数据
修正，因此平台逻辑改为：

- 无 context parallelism 时允许 async DFlash。
- 开启 DCP/PCP 时仍关闭 async DFlash，并输出警告。

NPU 侧修正位于：

```text
vllm_ascend/_310p/model_runner_310p.py
vllm_ascend/_310p/block_table.py
```

执行顺序为：

1. `accepted_count` 保留在 NPU。
2. 按请求重排上一步 accepted count。
3. 在 NPU 上修正 `num_computed_tokens`。
4. 由修正后的计数重新生成 positions。
5. 使用 Torch NPU 路径重新生成 slot mapping。
6. 再生成 `seq_lens`，必要时修正 mRoPE/XDRoPE position drift。

因此，`platform.py` 不参与每 token 的数值计算，但它防止尚未覆盖的
context parallel 组合误入 async 路径。删除该门控会扩大当前未验证
配置的错误风险。

## 8. 调试日志备份

调试阶段曾新增：

```text
vllm_ascend/spec_decode/dflash_debug.py
```

该调试版本覆盖以下关键边界：

- target auxiliary hidden states。
- Copy/Expand 的输入与输出。
- context KV projection、逐层 RoPE 和 cache 写入。
- SplitFuse 前后的 metadata、mask 和输出。
- CausalConv/GDN 输入、递归输出和 state。
- draft logits、draft/target vocab ID 映射。
- rejection sampler 的 accepted count 和最终 token。

调试日志不是每步全量打印，而是每个对象/日志点打印前 4 次，之后仅打印
2 的幂次调用；tensor 只取有界样本并记录 shape、dtype、stride、
有限值数量、范围、均值和头部值。

日志取样会触发 NPU 到 CPU 的同步。正式分支已删除日志辅助模块、
tensor 采样和所有调用点；含日志版本保存在：

```text
/home/qzh/vllm-ascend-310p-dflash-debug
/home/qzh/backups/vllm-ascend-310p-dflash-with-logs-20260725.bundle
```

后续定位问题时可在独立调试副本的
`debug/310p-dflash-with-logs` 分支继续开发，再将纯功能改动同步到
正式仓库，避免把同步日志带回发布分支。

## 9. 验证结果

### 9.1 K=15 接受率

| 环境 | 整体接受率 | 平均接受长度 | Position 0 | Position 7 | Position 14 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 修复前 310P | 很低 | 未记录 | 68.37% | 0.68% | 0.16% |
| 修复后 310P，concurrency=1 | 38.75% | 6.81 | 88.68% | 32.57% | 11.24% |
| 修复后 310P，concurrency=4 | 35.71% | 6.36 | 84.41% | 29.65% | 9.60% |
| 910B 历史参考 | 未记录 | 未记录 | 90% | 37% | 11% |

concurrency=4 比 concurrency=1 略低属于批次与请求内容混合后的合理
变化，曲线形状一致，没有再次出现多请求下后半段崩塌，说明
per-request context KV、block table 和 slot mapping 基本一致。

### 9.2 功能与测试

- 使用真实 `Qwen/Qwen3.5-9B` target 权重和
  `z-lab/Qwen3.5-9B-DFlash` draft 权重完成服务启动。
- K=9 至 K=15 的路径已覆盖，K=15 完整生成正常。
- 实际问答“简单回答红楼梦的内容”可以返回连贯答案。
- DFlash/310P 相关单元测试结果：20 passed。
- 相关 Python 文件通过 Ruff 和 codespell。
- 完整 `format.sh ci` 曾因环境访问 GitHub pre-commit hook 的 TLS
  中断而无法完成；这是网络问题，不是检查项失败。

## 10. 主要文件索引

### 自定义算子

```text
csrc/moe/copy_and_expand_dflash_inputs/
csrc/moe/causal_conv1d_v310/
csrc/attention/recurrent_gated_delta_rule_v310/
csrc/torch_binding.cpp
csrc/torch_binding_meta.cpp
```

### 310P DFlash 主流程

```text
vllm_ascend/_310p/spec_decode/dflash_model_310.py
vllm_ascend/_310p/spec_decode/dflash_proposer_310.py
vllm_ascend/_310p/spec_decode/llm_base_proposer_310.py
vllm_ascend/_310p/ops/gdn_attn_builder_310.py
vllm_ascend/_310p/ops/fla/gdn_310.py
vllm_ascend/_310p/ops/fla/cumpute_causal_conv1d_metadata_310.py
vllm_ascend/_310p/ops/rotary_embedding.py
vllm_ascend/_310p/attention/
```

### 调度和 cache 元数据

```text
vllm_ascend/_310p/model_runner_310p.py
vllm_ascend/_310p/block_table.py
vllm_ascend/platform.py
```

### Patch 和采样

```text
vllm_ascend/patch/worker/patch_idex_310.py
vllm_ascend/spec_decode/llm_base_proposer.py
vllm_ascend/_310p/sample/rejection_sampler.py
vllm_ascend/sample/rejection_sampler.py
```

## 11. 与初始分支的功能差异

| 能力 | 初始适配 | 当前修正版 |
| --- | --- | --- |
| 310P DFlash/DSpark patch 接入 | 有 | 保留 |
| AscendC Copy/Expand | 有 | 保留并在真实流程验证 |
| 非因果 SplitFuse draft attention | 有 | 保留，正式版不打印 tensor |
| context KV 预计算 | 有 | 改为逐层物理 slot 写入 |
| PyTorch rejection sampler | 有 | 保留，正式版不打印 accepted count |
| K=15 GDN verification | 不完整，窗口仅 8 | 窗口 16，K=15 正常 |
| CausalConv FP16 staging | 存在覆盖风险 | 独立 staging，补齐同步 |
| GDN state 提交 | 存在流水线竞态 | 补齐 V/S、MTE3 同步 |
| async accepted-count 修正 | CPU 乐观元数据可能漂移 | 单 rank 全程 NPU 修正 |
| 混合 64/128 cache slot | 一套全局 slot | 按层构建和使用 slot |
| 调试诊断日志 | 少量 | 正式版移除，独立调试备份保留 |
| Qwen3-VL draft 视觉算子草稿 | 初始分支包含 | 当前文本模型范围未移植 |

最后一项属于范围差异：当前验证目标是 Qwen3.5-9B 文本 DFlash，
启动配置关闭多模态输入，因此未把初始分支中的 Qwen3-VL 视觉草稿
算子作为本次修复的一部分。若后续适配 Qwen3-VL DFlash，需要单独
评审和验证该部分，不能据此认为当前已支持视觉 DFlash。

## 12. 当前限制与后续建议

- 当前真实权重验证以 eager 模式、单机 310P 为主。
- async DFlash 的单 rank 元数据路径已经实现，但 context parallel
  组合仍由平台层关闭。
- 正式版本不含 tensor 调试日志；性能测试不会再承担该同步开销。
- 混合 KV cache 的修复基于真实 tensor shape，后续若 cache layout
  再变化，应继续以实际分配结果为准，不能回退到固定常量。
- 后续回归测试至少应覆盖 K=9、K=15，concurrency=1、4，以及
  64/128 两类 draft attention layer 的 slot 一致性。

## 13. 可复现的 Git 对比命令

```bash
# 当前修正版相对官方基线
git diff --stat 5f6faa0c..5ed7e89d
git diff --name-status 5f6faa0c..5ed7e89d

# Popeyesxs 初始 DFlash 自定义提交集
git log --oneline 2ee50f38..a1847d1c
git diff --stat 2ee50f38..a1847d1c

# 当前四个功能提交
git log --reverse --stat 5f6faa0c..5ed7e89d
```

由于两条开发线的上游基线不同，不建议直接把
`git diff a1847d1c..5ed7e89d` 的所有差异解释为本次修复；该命令
还会混入两边上游版本的文件新增、删除和重构。
