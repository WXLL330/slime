# MiniCPM5 Coding Agent 训练验收

目标分支 `integration/sm120-coding-agent`。2026-12-28，本机 4 × L40，主机内存上限 128 GiB。勾选表示该项在注明的范围内验证通过。本文不将 BF16、离线回放或缩层模型的结果计入 SM120 全量 MXFP8 验收。

## 分支和运行时

- [x] [独立补丁包](../../docker/patch/v0.5.15.post1-sm120/README.md) 在 Slime 仓库外验证。干净基线首次应用修改 SGLang 80 个文件和 Megatron 21 个文件，重复执行无改动。与本机对比，仅多出预期的暂停后处理修复。
- [x] 验证 --check、错误版本、已有部分补丁、同名未跟踪文件和第二个仓库冲突。预检冲突时不改写第一个仓库，保留无关暂存修改。

- [x] 合并低精度分支至 f06af3b2，合并提交 308f4b44。包含 CrossThink 奖励和 Qwen3.5 MXFP8 代码。
- [x] 原生 MiniCPM5 补丁与 exp 工作区 SHA256 一致，提交 29361434。使用 SGLang 0.5.15.post1 基线 0b3bb0cbe3。
- [x] 在干净源码依次应用 Slime、top-p、HiCache、pull weights、deterministic、SM120、暂停后处理、原生模型和审计补丁，并反向检查后四项。
- [x] 原生模型和工具调用测试通过 330 项及 15 个子测试。排除需要另行下载 DeepSeek tokenizer 的 20 项。
- [x] BF16 完整模型单卡加载，Triton Attention/MoE，关闭共享专家融合。in_place 暂停、权重后处理、恢复均 HTTP 200，恢复后问答、工具和缓存探针通过。未发送新权重。
- [x] 由本机 Slime 镜像准备私有运行时，四项补丁反向检查通过，旧 GLM 运行时被拒绝。

## 权重与低精度

- [x] 运行 test_mxfp8_weight_sync.py、test_hf_to_megatron.py、test_sm120_mxfp8_init.py，共 88 项通过。
- [x] 完整 28 层 BF16 checkpoint 转换为 MXFP8，6 个分片。用训练侧 HF → Megatron → convert_to_hf 生成同步张量，26,425 个张量与磁盘逐字节一致，包含 13,156 个缩放因子。此项未经过跨进程传输。
- [ ] 真实 SM120 TP2 加载 MXFP8 模型，验证原生模型的权重和 scale 装载。
- [ ] SM120 训练侧 TE dense/grouped 的 TN、NN、NT 以及 rollout 侧 CUTLASS、Triton top-16 均产生 E4M3 和 UE8M0 证据。

## Colocate 与在线训练

- [x] L40 BF16 colocate 启动两个 TP2 引擎，均成功释放 rollout 显存。裁剪自原模型的第 0、1 层，保留 160 专家、top-16、门控注意力和完整词表。
- [x] 两个 TP2 引擎的 get_weight_version 均从 default 变为 1，切换至 Megatron TP2、EP4、CP1 训练。
- [x] 两条历史 Agent 轨迹（奖励 0 和 1）回放，step 0 完成 Adam 更新，loss 0.011469、grad_norm 3.253475、学习率 1e-6，优化器耗时 2.05 s。
- [x] 更新后两个引擎的权重版本均从 1 变为 2，update_weights_from_tensor 和 continue_generation 成功。同步 1.973 s，恢复 0.014 s，本步总计 30.579 s。
- [ ] SM120 MXFP8 colocate 完成同样的更新和同步，检查量化后处理与显存释放。
- [ ] SM120 全量 4+4 异步训练验证 distributed 同步、in_place 暂停与继续。
- [ ] E2B 在线生成、工具调用、评分、轨迹拼接与 top-p 对齐，检查有效训练 token。
- [x] 保存 iter_0000000 的分布式权重与调度器，使用 stateless Adam 和 --no-save-optim。
- [x] 从分布式 checkpoint 读取第 0 层注意力输出投影，较初始 BF16 权重有 269,064 / 8,388,608 个元素改变，最大绝对差 1.90735e-6。
- [x] 恢复 iter_0000000 和原调度器，使用相同历史样本，step 1 的 loss 为 0.011106、grad_norm 为 3.252726。
- [x] 续训保存 iter_0000001，首层输出投影较第 0 步又改变 268,566 个元素。两个引擎在重启后各自经历 default → 1 → 2。两次成功回放进程均以 0 退出。

## 本机复现记录

- 第一轮在 finalize_model_grads 的 broadcast 创建 34,210,176 字节 NCCL 共享内存段时失败，/dev/shm 上限 2 GiB。该轮无参数更新。
- 第二轮仅设置 NCCL_SHM_DISABLE=1、NCCL_IB_DISABLE=1、NCCL_BUFFSIZE=1048576，绕开容器共享内存限制。
- [x] Agent 前缀拼接和采样回放 39 项通过。
- [x] Colocate 空权重分桶 2 项通过。补齐测试替身缺少的 requires_post_process_after_update 导入。
- [x] 用模拟审计记录检查 4+4 异步和 8 卡 colocate 的进程数及缺失 GEMM 记录时的拒绝行为。

### 复现 BF16 回放

在 Slime 根目录运行。准备两层 checkpoint 时，从 15B 模型保留所有非层参数及 model.layers.0、model.layers.1 的权重，不重新初始化。同步生成对应的 safetensors 索引，保留 tokenizer 和 config，将 num_hidden_layers 改为 2。此配置只检查训练和同步，不评估答题质量。

设置 HF_CHECKPOINT 为上述目录，PROMPT_DATA 为任务 JSONL，REPLAY 为包含同组两条历史轨迹的 Slime forge 文件。使用不同奖励以检查有效梯度。SAVE 指向新的 checkpoint 目录。

```bash
SGLANG_PYTHON_DIR=$(bash examples/coding_agent_rl/prepare_minicpm5_runtime.sh bf16)
export SGLANG_PYTHON_DIR HF_CHECKPOINT PROMPT_DATA REPLAY
export NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_BUFFSIZE=1048576
args=(--colocate --num-gpus-per-node 4 --rollout-num-gpus 4
      --num-layers 2 --moe-layer-freq '[0,1]' --sglang-context-length 8192
      --rollout-max-context-len 8192 --rollout-max-response-len 2048
      --sglang-mem-fraction-static 0.32 --sglang-disable-custom-all-reduce
      --save-interval 1)
smoke=examples/coding_agent_rl/run_minicpm5_15b_smoke.sh
bash "$smoke" "${args[@]}" --save "${SAVE:?}"
```

第一次恢复时，模型已读入，但将 num-rollout 从 1 增加到 2 导致调度器总样本数从 2 变为 4，Megatron 拒绝加载。续训应明确保留原先的常量学习率调度器。

```bash
bash "$smoke" "${args[@]}" --load "$SAVE" --save "$SAVE-resumed" \
    --num-rollout 2 --start-rollout-id 1 --use-checkpoint-opt-param-scheduler
```

## 旧实现的历史证据

2026-12-22 的 `output/minicpm5-mx/run-112425/train.log` 记录了旧模型在 SM120 的三次 MXFP8 更新，step 0、1、2 同步分别用时 140.113、39.464、10.960 秒。同目录 interventions.log 显示前两次同步期间有手动 pause_generation 和 abort_request，不能用这些耗时衡量无干预性能。最后 Ray 在清理 rollout manager 时超时，进程退出码为 1。该记录只能证明既有训练和同步路径运行过。本轮按要求暂缓 SM120 验收，未在 L40 上尝试运行 MXFP8 GEMM。

## 证据和限制

本机日志位于 `output/minicpm5-native-20261228/`，不随 Git 提交。train2.log 和 train4.log 分别是首次成功更新和续训，versions.log 和 versions4.log 记录两台引擎的版本，compare.log 记录输出投影元素变化。保存时 Megatron 报告不同 rank 的公共状态中 args 对象不一致，未定位具体字段。两次保存均完成，第 0 步 checkpoint 已成功恢复。没有验证完整 28 层训练、线上 E2B 或 Docker 镜像构建。
