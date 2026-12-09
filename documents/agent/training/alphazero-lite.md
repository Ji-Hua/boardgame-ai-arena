# AlphaZero-lite：冻结 D2 CNN 的搜索与自我博弈基准

这是现有系统内的小规模实验。训练在 `training` 上运行，沿用 Rust 规则、CNN observation / action mask、反射变换、逐 checkpoint 诊断、Arena、Decision Lab 和 MLflow。方法参考 [AlphaZero 论文](https://arxiv.org/abs/1712.01815)，没有扩大网络或引入额外搜索启发式。

## 实验边界

冻结起点是 `cnn_policy_d2_2k_update012000`（`quoridor-cnn-policy v6`），SHA256 为 `09ce6ba9b46ad1cde01407f8293da41fffe7c44492f41f8bab4850c1a1a0c5a4`。原 checkpoint 和生产 champion 不参与修改。

| 对照 | Actor | Value | 选步 |
|---|---|---|---|
| A | 原 D2 CNN | 无 | 合法 logit argmax |
| B | 与 A 参数逐字节相同 | 真实对局校准后冻结 | 50 simulations PUCT |
| C / policy | 从 B 初始化，2,000 局联合训练 | 联合训练 | 合法 logit argmax |
| C / MCTS | 同一个 C checkpoint | 同一个 Value Head | 50 simulations PUCT |

保留 7×9×9 编码、32/64/64 CNN、256 维共享隐藏层和 209 个策略 logits；增加 `Linear(256, 1) + tanh`，新增 257 个参数。checkpoint 内保存 actor、value 和模型配置；旧 checkpoint 仍按旧方式加载。无搜索推理仍只使用原 209 个 logits。

## 初始 Value Head

新增 head 权重和偏置先置零，不把随机输出当成有效叶评估。先生成 1,024 局：一半为冻结策略的随机采样自我博弈，一半对 Greedy，后者均衡 Greedy 的执手。采样温度 0.8，随机前缀 0–24 步。所有状态用实际终局结果标注当前执手的 `z ∈ {-1, 0, 1}`。

校准完成后，正式自我博弈的随机前缀排除直接到达目标行的走子。早期收集器在第 1,043 个前缀遇到终局后停止；原尝试的 1,024 局、2 个 checkpoint 和日志保留，完整重跑使用 `03-selfplay.json`。该修复和固定最终模型 ID 已在独立测试前写入 `protocol-amendment.json`。

按完整游戏划分：`episode % 5 == 0` 的 204 局作校准验证，其余 820 局训练。仅 Value Head 更新，actor 哈希必须不变。使用共享 X/Y 反射，训练 16 epochs，以验证 MSE 选择 head；如果不优于恒定 0 或训练集均值，回退到较好的常数预测。这个验证集用于 head 校准，不是最终对战测试集。

本次校准验证 MSE：恒定 0 为 **0.662156**，拟合 head 为 **0.637254**；非和局样本的符号正确率 **59.16%**，选中 epoch 11。无需常数回退，但预测能力有限。Actor 参数哈希仍为 `7987e2456e8e279248d713e3b5f8c36d2ae1dd163f7b521169337b1adeb491c9`。

可选 Value 结构（2026-12-07）：`alphazero.value_arch` 为 `{"source": "hidden" | "conv", "width": N}` 时，Value Head 改为 `Linear(输入, N) + ReLU + Linear(N, 1) + tanh`，输入是策略隐藏层（256 维）或卷积特征（5,184 维）；输出层权重和偏置置零，未校准时预测 0。不设置时仍是原来的 `Linear(256, 1)`，旧 checkpoint 按原方式加载。checkpoint 的 `model_config.cnn_value_arch` 记录结构；校准只更新 Value Head，actor 哈希检查不变；卷积输入的特征按批次现算，不整体缓存。`calibration_weight_decay`（默认 0）可选。Arena、Decision Lab 和搜索共用 `forward_policy_value`，无需单独适配。

## 搜索与训练

`agent_system/runtime/search/puct.py` 是训练、Arena 和 Decision Lab 共用的实现。

- 每步新建树。合法动作 prior 来自 masked softmax；选择 `Q + c_puct × P × sqrt(1 + ΣN) / (1 + N)`，`c_puct=1.5`，未访问边 Q=0。
- 每步 50 次完整模拟，不把根网络调用算成模拟。根和新叶的网络行数单独计为 `model_evaluations`，实际 batch 调用计为 `forward_batches`。
- 每条边的 Q 都是其父节点执手的视角；回传时逐边检查执手并换号。引擎终局使用真实胜者，优先于任何截断；不依赖“终局 current_player 一定是谁”的假设。
- 搜索路径遇到相同完整 observation 时按 0 回传；128 层深度上限也按 0 截断。这是实验搜索约定，不是 Rust 规则宣告和棋。没有跨根历史、tree reuse、transposition table、virtual loss 或战术选步覆盖。
- 32 局并行收集，独立树每轮各推进一次模拟，再批量计算新叶。每个棋局拥有独立可复现 RNG；不同树之间不共享访问统计。
- 自我博弈根噪声为 25% Dirichlet(0.15)，前 24 步按访问比例采样，此后取最多访问动作。访问次数同分时取最大 prior，再取最小动作索引。评估禁用噪声和采样。
- 一局真实获胜时赋 ±1；三次完整状态重复或达到 160 步时显式判实验和局并赋 0。分别记录原因。前缀不进入 policy/value 训练样本。
- 保存每步 `(obs, legal, pi, outcome, episode)`，`pi=N/ΣN`，最终结果按各步当前执手换号。只训练这些 MCTS 访问分布和最终回报，没有教师交叉熵或距离奖励。
- 64,000 状态 replay，batch 256，每批游戏 64 次 AdamW 更新，lr=2e-5，weight decay=1e-4，梯度范数上限 1，loss 为 masked soft cross-entropy + value MSE。反射时同步置换 pi，当前执手价值不变。
- 在 512 / 1,024 / 2,000 局保存并做 Greedy 诊断，最终比较固定使用 2,000 局模型，不按测试胜率挑 checkpoint。

策略学习、价值学习和搜索预算都很小。本实验只检验这套配置，不代表 AlphaZero 方法的能力上限。

## 评估与工具接入

继续使用 `scripts/evaluate_cnn_repair.py` 锁定无搜索 checkpoint、生成独立开局并运行既有诊断；再把同一 `holdout/selection.json` 传给 `scripts/run_benchmark_matrix.py --book`。后者支持 roster 中可选的 `matchups`，仅安排本实验需要的组合。

每个组合固定 100 个独立开局、200 局，逐开局交换执手，300 步上限，CPU 单 Torch 线程。固定对手为 Greedy、Minimax D1/D2、原 D2 CNN 和 `cnn_rl_ppo_imitation_ep04096`。标准初始局面两局作为单独 control，不混入排名。最终开局排除历史已记录训练状态、此次校准/自我博弈状态及历史评估开局的反射同类；同一新开局集合也按反射去重。

Arena 原有的确定性循环检测、W/D/L、pair-level Hoeffding score CI 保持使用；增补 W/D/L 比例各自的 pair-level CI、p50/p95/平均决策延迟、搜索成本、一步制胜漏判和重复率。置信区间的抽样单位是开局对，不能把两局当作独立样本；训练只跑一个 seed，区间不描述训练随机性。

`diagnose_checkpoint(..., search={...})` 复用相同的 50 局开发诊断及 18 个立即获胜探针。搜索模式回放检查实际搜索动作；策略梯度仍对应网络 logits，不是不可微搜索的梯度。开发诊断不参与最终统计结论。

Decision Lab 的神经网络页对带 Value Head 的模型显示 `PUCT / Value`：可设置 1–200 simulations 和 c_puct，查看当前执手 Value、每个合法动作的 prior、N、N/ΣN、Q 及计算量。主棋盘保持无搜索策略分析；搜索表高亮 MCTS 选择，支持导出 `neural_search`。API 为 `POST /api/neural/search`，与 Arena 调用同一个搜索函数。未经校准/训练的 head 会被拒绝。

模型目录继续由 `publish_cnn_repair.py` 发布，普通 `dqn` agent 表示 actor-only；同一 SHA 的 `_mcts50` agent 表示搜索变体。MLflow 继续注册 `quoridor-cnn-policy`，附加 value 状态、父 checkpoint SHA 和搜索配置；不更改 champion alias。

## 复现与产物

配置位于 `agent_system/training/configs/cnn_alphazero_lite/`；`protocol.json` 在对战评估之前锁定。训练目录是 `/home/jihua/quoridor-data/experiments/cnn-alphazero-lite-20261021`，所有权重、数据、审计与日志都在 Git 之外。

```bash
# 在 training:/home/jihua/workspace/boardgame-ai-arena 中运行。
.venv/bin/python scripts/train_cnn_repair.py --config agent_system/training/configs/cnn_alphazero_lite/01-calibration.json
.venv/bin/python scripts/train_cnn_repair.py --config agent_system/training/configs/cnn_alphazero_lite/03-selfplay.json
```

现有输出目录不会被覆盖。复跑需选择新的外部 output / checkpoint_dir，第二阶段 parent 路径与 SHA 必须改成此次新校准 checkpoint。即使模型参数相同，checkpoint 序列化时间/ID 也会使文件 SHA 改变。

每个训练目录包含：完整配置和输入 SHA、源码 tar/manifest、训练逐局记录、按批保存的训练样本、训练状态 geometry keys、实际计算量、checkpoint 与诊断。训练状态快照用于审计，当前 runner 不提供中断续训；可从固定 seed 完整重跑。CUDA events 是所标注区间的经过时间，可能包含调度间隙，不能当作独占 GPU kernel 时间。

聚合记录为 `assessment.json`、`holdout/comparison.json`、`holdout/arena/report.json`，逐局动作保存在现有 Arena blocks 中。MLflow 同时保留成功与失败 checkpoint 以及训练数据、校准报告和对局证据。

## 验证

```bash
PYTHONPATH=.:backend-server .venv/bin/python -m pytest \
  agent_system/training/tests/integration/test_alphazero_lite.py \
  agent_system/analysis/tests/units/test_mcts.py \
  agent_system/evaluation/arena/tests/integration/test_matrix.py -q
cd decision-lab
node --test tests/units/*.test.js
```

测试覆盖合法性、访问归一化、批量/单树一致性、双方终局、每层回传视角、对手立即获胜、路径重复、soft-target 非法动作梯度屏蔽、反射置换、实际训练数据/回报、校准不改变 actor、checkpoint 往返、Decision Lab 与 Arena 选择一致性及费用计数。

## 2026-10-21 实测结果

已完成正式 2,000 局 MCTS self-play、3,800 局独立 Arena 比赛和 38 局标准开局 control，没有非法动作或 forfeits。正式训练生成 41,909 个状态，执行 2,095,450 次模拟、1,889,433 个神经状态评估、4,032 次梯度更新；训练 wall time 699.82 秒。校准和失败尝试的成本另外保留，不计入正式 2,000 局。

| 方法 | Greedy 胜 / 和 / 负 | Greedy 得分及 95% CI | 同局面 CPU 平均延迟 |
|---|---:|---:|---:|
| A 原 D2 CNN | 115 / 0 / 85 | 57.5% [43.9%, 71.1%] | 1.01 ms |
| B 冻结策略 + MCTS | 120 / 0 / 80 | 60.0% [46.4%, 73.6%] | 38.45 ms |
| C 训练后，无搜索 | 75 / 0 / 125 | 37.5% [23.9%, 51.1%] | 1.00 ms |
| C 训练后 + MCTS | 105 / 0 / 95 | 52.5% [38.9%, 66.1%] | 37.79 ms |

延迟是比赛完成后，对相同 100 个开局串行、预热并轮换方法顺序测量，详细记录在 `holdout/latency.json`；Arena 内实际中后盘延迟另外保存。`assessment.json` 含所有固定对手的 W/D/L 和区间、配对差值、计算量、一步制胜漏判和重复率。对 Greedy 的 B−A 为 +2.5 个百分点，保守配对 CI 跨零；不能认为已经证明搜索变强。

C 无搜索对 Greedy 下降 20 个百分点，对原模型为 7 胜 / 106 和 / 87 负；搜索能恢复部分棋力，但本轮没有得到优于原模型的候选。C 搜索对 D2 为 2 胜 / 99 和 / 99 负，得分上升主要来自和局，不能解释成超过老师。原模型和 champion 保持不变。

校准与正式训练的 3,024 局、88,941 个样本经过 Rust 重放核对，胜者、当前执手、最终回报均无不一致。18 个既有立即制胜探针中，B 的 Value 有 5 个负值，C 有 4 个；actor 和 MCTS 都能 18/18 取胜。共同对手上的 C 放墙比例由原模型的 22.5% 降至 10.9%，提示需要检查策略保留与状态覆盖。它们是后续消融的依据，不是已证明的唯一退步原因。

下一轮先保持 actor 冻结，改善 Value 的中盘/战术覆盖；再独立比较 50/100/200 次搜索；确认搜索目标有效后，分别尝试更小更新幅度或教师 imitation 约束，最后用多 seed 验证。不要把这些改动一次混合。本轮详细结论和复现记录位于外部实验目录的 `benchmark-report.md`。最终回归验证为 140 个 Python 测试和 8 个 Decision Lab JavaScript 测试通过。


[MLflow 实验 8](http://192.168.68.88:8742/#/experiments/8) 保留 9 个 FINISHED run 和 1 个 FAILED run，六个 checkpoint 均 READY。B 为 `quoridor-cnn-policy v24`；正式 C 为 `v29`（`cnn_az_selfplay_fixed_ep02000`，SHA `c808a38d91d313a6b7819da5f4718e2a2d01f223241d1115a6d454218228da3e`）。v25–26 是中断尝试的已诊断 checkpoint，训练状态标记 failed；v27–28 是完整重跑的中间 checkpoint。现有 74 个模型注册索引和全部旧别名已核对不变。当前 [Decision Lab](http://192.168.68.88:8744/) 模型目录为 80 项。

## 2026-12-07 第二轮第一步：冻结 actor，扩大 Value 校准数据（平台 Jobs）

按上一轮建议，只改 Value 的校准数据，不训练 actor，并在 gate-v2 上同时比较 50/100/200 次搜索。全部通过平台 Jobs 运行（实验名 `alphazero-lite-r2`，源码 `6b10093`），配置在 `agent_system/training/configs/cnn_alphazero_lite_r2/`。

| 价值头 | Job | 校准局数 | 随机前缀上限 | 验证 MSE / 恒定 0 | 降幅 | 非和局符号正确率 | SHA |
|---|---|---:|---:|---:|---:|---:|---|
| B（第一轮） | — | 1,024 | 24 | 0.637 / 0.662 | 3.8% | 59.2% | `2b82d2d8…` |
| V4k | `job-20261207-234652-6806cc` | 4,096 | 24 | 0.611 / 0.639 | 4.5% | 61.1% | `891ff9ce…` |
| V4k-p48 | `job-20261207-234652-d0c98b` | 4,096 | 48 | 0.626 / 0.673 | 7.0% | 64.5% | `9c994082…` |

三者验证集不同，只能比相对恒定 0 的降幅。actor 哈希不变；每个校准约 95 秒。

门槛评测：`job-20261207-235228-8190d3`（9 个搜索候选）和 `job-20261208-020041-8e440d`（基线 A、第一轮 C）。gate-v2 每个组合 200 对新开局、400 局，逐开局交换执手；区间为开局对级 Hoeffding 95% CI（约 ±0.096）。Greedy 与 Minimax D1 在这批开局上逐局结果相同，下表只列 Greedy。

| 候选 | 平均决策 | Greedy | Minimax D2 | 冻结 D2 CNN（自身 actor） |
|---|---:|---:|---:|---:|
| A 原 D2 CNN，argmax | 4 ms | 0.608 | 0.163 | 0.500 |
| C 第一轮训练后，argmax | 4 ms | 0.367 | 0.171 | 0.242 |
| C + MCTS 50 | 181 ms | 0.495 | 0.251 | 0.466 |
| B + MCTS 50 / 100 / 200 | 130 / 264 / 535 ms | 0.635 / 0.640 / 0.647 | 0.141 / 0.136 / 0.115 | 0.560 / 0.605 / 0.632 |
| V4k + MCTS 50 / 100 / 200 | 139 / 274 / 541 ms | 0.625 / 0.627 / 0.635 | 0.122 / 0.106 / 0.114 | 0.566 / 0.600 / 0.609 |
| V4k-p48 + MCTS 50 / 100 / 200 | 140 / 278 / 659 ms | 0.632 / 0.625 / 0.620 | 0.131 / 0.115 / 0.131 | 0.575 / 0.584 / 0.620 |

泄漏检查：gate-v2 开局书只排除了蒸馏训练集，三次校准的自我博弈经过了其中部分开局的对称同类（B 24、V4k 57、V4k-p48 56 个，合计 70 个）。在剩余 130 个“干净”开局上重算，各候选的相对顺序与结论不变（例如对 Greedy：A 0.554，搜索候选 0.531–0.581；对自身 actor：A 0.500，B+200 0.635）。

结论：
- 校准数据扩大 4 倍、前缀加长后，Value 验证 MSE 只小幅改善，对局上与 B 没有可分辨差异（同预算差值 ≤ 3 个百分点，远小于区间宽度）。线性 Value Head 接在冻结的 256 维特征上，加数据的收益已经很小；下一步要改的是 Value 的容量或标签，而不是数据量。
- 搜索对 Greedy 只有 +1–4 个百分点，区间跨零；对自身 actor 稳定提升并随预算单调上升（B：0.560 → 0.605 → 0.632，主要是和局转为胜局）；对 Minimax D2 反而略降（和局转为负局）。200 次搜索的延迟是 50 次的约 4 倍。
- 第一轮 C 在 gate-v2 上复现了退步（对 Greedy 0.367，对自身 actor 0.242），与 gate-v1 结论一致。
- 本轮没有候选优于原模型到可以晋升的程度；没有晋升或更改 champion。

## 2026-12-08 第二轮第二步：Value Head 容量（MLP）

上一步的结论是瓶颈在 Value 的容量或标签，而不是数据量。这一步只改容量：用 `value_arch`（`c8aac63`）把线性头换成 `Linear(输入, 128) + ReLU + Linear(128, 1) + tanh`。校准对局与 V4k-p48 完全相同（4,096 局，随机前缀上限 48，同一 seed；`training-state-keys.json` 逐字节一致），校准 epoch 从 16 增至 32，其余配置不变。actor 冻结，哈希仍为 `7987e245…`。源码 `2ac1e23`，配置 `03-value-hidden-mlp.json`、`04-value-conv-mlp.json`。

| 价值头 | Job | 输入 | Value 参数 | 选中 epoch | 验证 MSE / 恒定 0 | 降幅 | 非和局符号正确率 | SHA |
|---|---|---|---:|---:|---:|---:|---:|---|
| V4k-p48（线性，上一步） | `job-20261207-234652-d0c98b` | 隐藏层 256 | 257 | 13 | 0.626 / 0.673 | 7.0% | 64.5% | `9c994082…` |
| Hmlp | `job-20261208-025937-2908dd` | 隐藏层 256 | 33,025 | 22 | 0.582 / 0.673 | 13.4% | 68.7% | `2456f419…` |
| Cmlp | `job-20261208-025937-eeea63` | 卷积特征 5,184 | 663,809 | 7 | 0.559 / 0.673 | 16.9% | 70.1% | `285d900a…` |

三者共用同一个验证集（819 局、32,659 个状态），MSE 可以直接比较。每个校准约 140 秒。

门槛评测：`job-20261208-030454-7c7a19`，gate-v2，协议与上一步相同（每组合 200 对开局、400 局，开局对级 Hoeffding 95% CI 约 ±0.096）。A、B 和 V4k-p48 的数据取自上一步的两个 Job，未重跑。

| 候选 | 平均决策 | Greedy | Minimax D2 | 冻结 D2 CNN（自身 actor） |
|---|---:|---:|---:|---:|
| A 原 D2 CNN，argmax | 4 ms | 0.608 | 0.163 | 0.500 |
| B + MCTS 50 / 100 / 200 | 130 / 264 / 535 ms | 0.635 / 0.640 / 0.647 | 0.141 / 0.136 / 0.115 | 0.560 / 0.605 / 0.632 |
| V4k-p48 + MCTS 50 / 100 / 200 | 140 / 278 / 659 ms | 0.632 / 0.625 / 0.620 | 0.131 / 0.115 / 0.131 | 0.575 / 0.584 / 0.620 |
| Hmlp + MCTS 50 / 100 / 200 | 135 / 270 / 551 ms | 0.635 / 0.635 / 0.645 | 0.121 / 0.100 / 0.066 | 0.620 / 0.634 / 0.646 |
| Cmlp + MCTS 50 / 100 / 200 | 194 / 378 / 736 ms | 0.640 / 0.640 / 0.630 | 0.116 / 0.096 / 0.078 | 0.640 / 0.676 / 0.711 |

对 Minimax D2 的 W/D/L（400 局）：Hmlp 50 / 100 / 200 分别为 6/85/309、9/62/329、6/41/353；Cmlp 为 11/71/318、12/53/335、11/40/349。对自身 actor，Cmlp 200 为 173 胜 / 223 和 / 4 负。

泄漏检查：用 `agent_system/evaluation/arena/books.py` 的 `geometry_key` 把 gate-v2 开局与各次校准的 `training-state-keys.json` 比对，复现了上一步的计数（B 24、V4k 57、V4k-p48 56，并集 70）。Hmlp 和 Cmlp 都是 56 个，与 V4k-p48 相同，并集仍为 70。在剩余 130 个干净开局上：

| 候选 | Greedy | Minimax D2 | 冻结 D2 CNN |
|---|---:|---:|---:|
| A argmax | 0.554 | 0.171 | 0.500 |
| B + MCTS 50 / 100 / 200 | 0.569 / 0.573 / 0.581 | 0.123 / 0.127 / 0.110 | 0.554 / 0.617 / 0.635 |
| Hmlp + MCTS 50 / 100 / 200 | 0.565 / 0.565 / 0.569 | 0.104 / 0.085 / 0.062 | 0.621 / 0.629 / 0.638 |
| Cmlp + MCTS 50 / 100 / 200 | 0.569 / 0.581 / 0.558 | 0.119 / 0.094 / 0.087 | 0.640 / 0.669 / 0.704 |

结论没有变化。该复算在 Dev 上只读进行，使用 2026-11-22 存档 venv 中的引擎绑定，并以复现上一步计数作为一致性检查；它不是平台 Job，结果未写入 MLflow。

结论：
- 容量确实是校准误差的主要限制：同一批数据上，MLP 把相对恒定 0 的降幅从 7.0% 提到 13.4%（隐藏层）和 16.9%（卷积特征），卷积特征保留了策略隐藏层丢弃的价值信息。
- 更准确的 Value 没有转化为对外部对手的棋力。对 Greedy 与 A、B 无法区分（差值 ≤ 4 个百分点，远小于区间宽度）。对自身 actor 的提升更大（Cmlp 200：0.711），但主要来自把确定性循环和局变成胜局。
- 对 Minimax D2，两种 MLP 头都随搜索预算单调退步（Hmlp 0.121 → 0.066，Cmlp 0.116 → 0.078），全部低于无搜索的 A（0.163），也低于线性头。Value 越准、搜索越深，对 D2 越差，说明问题不在 Value 的拟合精度，而在搜索约定或 Value 在 D2 局面上的分布偏差（校准数据只来自自我博弈和对 Greedy）。在剩余 Value 改进之前，需要先定位这个退步。
- 继续增加 Value 容量或校准数据量都不是下一步；没有晋升或更改 champion。

下一步（第二轮第三步）：用与网络无关的启发式 Value 跑同样的 PUCT 对 D2，判断退步来自搜索本身还是网络 Value；同时在 D2 负局中抽取搜索改变 argmax 的局面，逐个检查 N、Q 与 Value。

## 2026-12-08 第二轮第三步：启发式 Value 与负局分歧（只读分析）

本节的拟合和分析在 Dev 上只读运行（2026-11-22 存档 venv，引擎源码此后未变），不是平台 Job，结果未写入 MLflow。

### 网络无关的路径 Value

在同一批 4,096 局校准对局里，用 Rust 引擎重放每个训练状态（与 Value 校准的 134,082 / 32,659 个训练/验证状态一一对应），只在训练集上拟合 `tanh(a·(对手距离 − 己方距离) + b·(己方剩余墙 − 对手剩余墙) + c)`：

| Value | 参数 | 验证 MSE（恒定 0 为 0.673） | 非和局符号正确率 |
|---|---:|---:|---:|
| V4k-p48 线性头 | 257 | 0.626 | 64.5% |
| Hmlp | 33,025 | 0.582 | 68.7% |
| Cmlp | 663,809 | 0.559 | 70.1% |
| 只用路径差 | 1 | 0.449 | 74.6% |
| path-v1（a=0.0999, b=0.0435, c=0.0352） | 3 | 0.427 | 81.2% |

冻结 actor 的特征没有编码好双方最短路径。`path-v1` 已作为 `search.value` 选项加入（`agent_system/runtime/search/puct.py` 的 `PATH_VALUES`）：保留网络的策略先验，叶子价值改用该公式，不需要 Value 头，但只接受输出策略 logits 的 checkpoint。

### 搜索对 D2 的退步来自循环和局被打破

所有候选对 Minimax D2 在 400 局里只赢 2–12 局（A：2 胜 126 和 272 负；Cmlp + MCTS200：11 胜 40 和 349 负）。得分的差异几乎全部来自确定性循环和局的数量。

在同一开局、同一执手下，比较 Hmlp + MCTS200 与 A：两局在搜索第一次改变 argmax 之前完全相同。143 个分歧点重新搜索后都复现了 Arena 中的走法。

- 257 局结果相同，112 局变差，31 局变好。变差的 112 局中，111 局是 A 与 D2 循环和局、搜索版本走出循环后输掉；变好的 31 局中，26 局是 A 输掉、搜索版本进入循环。
- 分歧点中位数为第 8 步；112 个中有 99 个是搜索选择了放墙（prior 中位数 0.09，A 的动作为 0.42；Q 中位数 0.15 对 −0.08）。
- 用 4 层 minimax 评价两步：搜索的走法更好 38 次、持平 55 次、更差 19 次。分歧那一步本身不是错着。

结论：对 D2 的"退步"是测量问题，不是搜索走出错着。真正的差距是：在分出胜负的对局中，A 对 D2 的胜率为 0.7%，最好的候选为 3.8%。为此新增 gate-v3（见下节），并把 path-v1 搜索放到 gate-v3 上评测。

## gate-v3：分开报告胜局与和局

`agent_system/evaluation/arena/gates/gate-v3.json` 沿用 gate-v2 的开局书文件、SHA、生成配方和种子，所以候选对确定性对手（Greedy、Minimax D2、冻结 D2 CNN）的对局与 gate-v2 逐局相同。改动如下：

- 去掉 Minimax D1：在这本开局书上，它与 Greedy 逐局结果相同。
- 新增 `minimax_d2_ties`：Minimax D2 加 `exact_ties`，先用全窗口重新确认根节点的并列最优动作，再用 `top_ties` 策略（`same_kind`）在与确定性选择同类型（走子或放墙）的并列动作中随机选一个。在全部并列动作中均匀随机会让 D2 弱一半（25 对开局上对 Greedy 23/50，原版 D2 为 44/50），因为它的并列顺序隐含了"优先走子"的偏好。同类随机版本对 Greedy 为 42/50，对原版 D2 为 29 胜 21 负。
- Arena 报告的每个格子和排名行都新增 `decisive_games`、`decisive_win_rate`、`cycle_draws`、`other_draws`，原有字段不变。随机对手的对局不会被判为确定性循环；打转的对局会下到 500 步上限，记为 `other_draws`。在上述 25 对开局上，A 对 `minimax_d2_ties` 有 10/50 局是这种和棋，所以换对手并不能消除和棋，起作用的是指标拆分。
- 主指标：对 `minimax_d2_ties`、`minimax_d2` 和 `greedy` 的胜局数与 `decisive_win_rate`。和局不作为棋力证据。

Jobs 的 `run_arena_matrix` 默认改为 gate-v3，`on_success` 增加 `arena:gate-v3`，arena 事件附带每个候选对每个对手的胜/和/负、循环和局与分出胜负胜率。gate-v3 的开局书就是 gate-v2 的文件；在全新的数据目录上，发布 hook 会先按 gate-v2 的配方生成它。

### gate-v3 结果：路径 Value 让搜索明显变强

Job `job-20261208-174749-f64163`（源码 `4780e94`，Training 12 CPU，104 分钟，MLflow run `ab930c3f6c3540bea78774fb4e00493c`），
报告在 `~/quoridor-data/jobs/runs/job-20261208-174749-f64163/arena/report.json`。每个对阵 400 局（200 对开局，交换先后手）。
A（argmax）对确定性对手的结果与 gate-v2 逐局相同（对 D2 都是 2 胜 126 和 272 负），开局书和种子复用得到确认。

每格依次为胜 / 负 / 循环和 / 其他和，括号内是分出胜负对局中的胜率：

| 候选 | 对 Minimax D2 | 对 minimax_d2_ties | 对 Greedy | 对冻结 D2 CNN | 平均每步 |
|---|---|---|---|---|---:|
| A（argmax） | 2/272/126/0（0.7%） | 2/277/0/121（0.7%） | 243/157（60.8%） | 37/37/326/0（50%） | 2 ms |
| A + path-v1 MCTS50 | 46/271/83/0（14.5%） | 66/257/0/77（20.4%） | 281/119（70.3%） | 166/4/230/0（97.6%） | 0.12 s |
| A + path-v1 MCTS100 | 95/231/74/0（29.1%） | 118/235/0/47（33.4%） | 301/99（75.3%） | 197/3/200/0（98.5%） | 0.27 s |
| A + path-v1 MCTS200 | 164/196/40/0（45.6%） | **201/171/0/28（54.0%）** | 315/85（78.8%） | 228/2/170/0（99.1%） | 0.55 s |
| Cmlp + MCTS100（网络 Value） | 12/335/53/0（3.5%） | 14/337/0/49（4.0%） | 256/144（64.0%） | 150/9/241/0（94.3%） | 0.37 s |

所有候选对 Random 都是 386–400 胜。排名（Elo）：minimax_d2 2599、minimax_d2_ties 2573、A-path-mcts200 2544、
A-path-mcts100 2458、A-path-mcts50 2394、Cmlp-mcts100 2311、A-argmax 2287、冻结 D2 CNN 2258、Greedy 2243。

结论：

- **Value 是瓶颈，而且问题出在网络特征上，不在搜索。** 同一套先验、同样 100 次模拟，只把叶子价值从 Cmlp 换成三参数的
  path-v1，对 D2 的胜局从 12 涨到 95，对 minimax_d2_ties 从 14 涨到 118。之前"搜索越多越差"是网络 Value 头造成的。
- **路径 Value 下，搜索随预算单调变强。** 对 minimax_d2_ties 的分出胜负胜率是 0.7% → 20.4% → 33.4% → 54.0%；
  MCTS200 以 201 胜 171 负第一次在分出胜负的对局中胜过 D2 级对手，对原版 D2 是 164 胜 196 负。
- **gate-v3 的指标拆分达到了目的。** 对 minimax_d2_ties 不再有循环和局。按 2026-12-08 计划的成功标准（对强对手的循环和局
  低于 10%）已满足；但下满 500 步的其他和局仍有 7%（MCTS200）到 30%（A），这些和局同样不作为棋力证据。
- 对冻结 D2 CNN 仍有 170–326 局循环和局：两边都是无记忆确定性的，循环无法避免；看胜负局即可。
- 成本：MCTS200 每步约 0.55 s，是 argmax 的数百倍；对 minimax_d2_ties 的长局（打转到 500 步）是 Job 最慢的部分。

不晋升任何模型（A-path-mcts200 在排名上仍低于两个 D2）。下一步：

1. 把路径信息交给网络：在观测中加入双方最短路径距离图（或剩余墙数平面），或用 path-MCTS 自对弈的结果训练 Value，
   目标是让网络 Value 至少达到 path-v1 的水平（验证 MSE 0.427）。
2. 用 path-v1 MCTS200（或更高预算）做策略改进的老师：在它的自对弈数据上蒸馏新的策略头，看 argmax 能否保留一部分增益。
3. gate-v3 的成本：考虑对随机对手把步数上限降到 200 左右，并单独报告上限和局；需要先确认不改变胜负结论。

## 2026-12-09 第三轮第一步：把路径信息交给 Value 网络

### 设计

第二轮的结论是：冻结 actor 的特征没有编码双方最短路径，而三参数的 path-v1 公式比所有网络 Value 头都准。本轮让 Value 头直接读取路径信息，actor（策略）保持冻结不变：

- `value_arch` 新增 `path: true`：在 Value 头输入后拼接 6 个路径特征（`agent_system/runtime/search/puct.py` 的 `path_features`），分别是己方、对方最短路径距离及其差（除以 8），己方、对方剩余墙数及其差（除以 10）。距离仍由 Rust 引擎计算。`source: "none"` 表示只用路径特征。
- Value 头结构为 MLP 加一条路径特征的线性旁路，两者的输出层都从 0 开始，未训练时预测 0。
- 采集数据时每行都保存路径特征；校准和自对弈只使用左右镜像增强，因为这是唯一保持双方终点行不变的对称（测试中逐状态核对过：镜像后的观测与镜像局面的观测相同，路径特征不变）。
- 搜索叶子的路径特征由 `TorchEvaluator` 从局面计算，所以带路径的 Value 头可以直接用 `search.value: "network"` 参赛。
- 引擎只提供标量最短路径长度，没有逐格距离图；Job 镜像里的引擎二进制要靠发布才能更新，所以本轮只用标量特征，不改 Rust。

代码在 `codex/az-r3-path-value-head`（`59ab7a0`），配置在 `agent_system/training/configs/cnn_alphazero_lite_r3/`。三个配置与第二轮 `04-value-conv-mlp` 完全相同（4,096 局、rollout 种子 2026120701、前缀 48、同一验证划分和优化器），只改 `value_arch`。

### Value 校准（验证集 32,659 个状态）

| Value 头 | Job | checkpoint | 参数 | 验证 MSE | 非和局符号正确率 | 选中 epoch |
|---|---|---|---:|---:|---:|---|
| path-v1 公式（对照） | — | — | 3 | 0.427 | 81.2% | — |
| Cmlp，第二轮（对照） | — | `285d900a…` | 663,809 | 0.559 | 70.1% | — |
| Pmlp：只用路径特征 | `job-20261209-013907-f3b8d3` | `cc5c0390…` | 264 | 0.419 | 81.5% | 32（最后一轮，仍在缓慢下降） |
| HPmlp：隐藏层 + 路径 | `job-20261209-013907-eed050` | `45d353fc…` | 33,800 | 0.418 | 81.6% | 13，之后过拟合 |
| CPmlp：卷积特征 + 路径 | `job-20261209-013907-295a0f` | `d7658dc1…` | 664,584 | 0.432 | 79.7% | 4，很快过拟合 |

加入路径特征后，MSE 从 0.559 降到约 0.42；在路径特征之上，actor 的特征几乎没有额外信息（HPmlp 只比 Pmlp 好 0.001，CPmlp 过拟合）。

### gate-v3 对局

Job `job-20261209-014723-8b9fa9`（源码 `59ab7a0`，Training 12 CPU，120 分钟，MLflow run `8d7c326f83c24986ba2cff26d91bf788`）。
每格依次为胜 / 负 / 循环和 / 其他和，括号内是分出胜负对局中的胜率。path-v1 两行来自上一轮的 `job-20261208-174749-f64163`：同一 gate、同一开局书和种子，可以直接比较。

| 候选 | 对 Minimax D2 | 对 minimax_d2_ties | 对 Greedy | 对冻结 D2 CNN | 平均每步 |
|---|---|---|---|---|---:|
| A + path-v1 MCTS100（参照） | 95/231/74/0（29.1%） | 118/235/0/47（33.4%） | 301/99（75.3%） | 197/3/200/0 | 0.27 s |
| Pmlp + MCTS100 | 80/244/76/0（24.7%） | 111/234/0/55（32.2%） | 303/97（75.8%） | 219/4/177/0 | 0.27 s |
| HPmlp + MCTS100 | 96/232/72/0（29.3%） | 109/242/0/49（31.1%） | 306/94（76.5%） | 203/3/194/0 | 0.28 s |
| CPmlp + MCTS100 | 63/251/86/0（20.1%） | 63/262/0/75（19.4%） | 291/109（72.8%） | 225/4/171/0 | 0.39 s |
| A + path-v1 MCTS200（参照） | 164/196/40/0（45.6%） | 201/171/0/28（54.0%） | 315/85（78.8%） | 228/2/170/0 | 0.55 s |
| HPmlp + MCTS200 | 162/200/38/0（44.8%） | 178/199/0/23（47.2%） | 320/80（80.0%） | 255/0/145/0 | 0.57 s |

所有候选对 Random 都是 400 胜。本次 Elo：minimax_d2 2876、minimax_d2_ties 2864、HPmlp-mcts200 2826、HPmlp-mcts100 2745、Pmlp-mcts100 2743、CPmlp-mcts100 2711、Greedy 2551、冻结 D2 CNN 2535。报告里的 `rank` 按各自对局的平均得分排序，候选只和门槛对手下棋，所以 rank 第 1 不代表超过 D2；Elo 也只在同一次报告内可比。

结论：

- **学到的路径 Value 与 path-v1 公式持平。** 每个对阵 400 局时，单格胜率的 95% 置信区间约为 ±5 个百分点；Pmlp、HPmlp 与 path-v1 的差异（对 minimax_d2_ties：MCTS100 时 32.2% 和 31.1% 对 33.4%，MCTS200 时 47.2% 对 54.0%）都在这个范围内或在边缘，不能说明哪一个更好。
- **actor 的特征对 Value 没有增益，卷积特征还有害。** CPmlp 的验证 MSE 只差 0.013，对局却明显更弱（对两个 D2 约 20%，HPmlp 约 30%），说明在 66 万参数的卷积输入上过拟合的 Value 头会把搜索带偏，验证 MSE 不足以反映这一点。
- **Value 这条线已经到头。** 在第二轮的校准数据上，Value 的验证 MSE 停在约 0.42，对局强度由路径信息决定；继续加大 Value 头没有意义。
- 不晋升任何模型。

下一步（第三轮第二步）：瓶颈转到策略先验和数据。

1. **用 path-MCTS 当老师蒸馏策略**：用 A + path-v1（或 HPmlp）MCTS200 自对弈，以访问分布为目标训练新的策略头或整个网络，看 argmax 和小预算搜索能否保留增益。
2. **让 actor 自己学路径几何**：重新训练带距离信息输入的网络。需要 Rust 引擎提供逐格距离图并发布新镜像，成本较高，放在第 1 项之后。
3. 校准数据来自冻结策略的自对弈，局面分布偏窄；第 1 项产生的自对弈数据也可用来重新校准 Value。
