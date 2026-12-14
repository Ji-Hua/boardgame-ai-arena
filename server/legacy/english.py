"""The English of every text in cards.py, by its Chinese text. The import stores both; tests check that none is missing."""
from __future__ import annotations

ENGLISH: dict[str, str] = {
    "MLP 基线":
        "MLP baseline",
    "初始基线":
        "Initial baseline",
    "首个可用模型。DQN，随机初始化，对随机策略训练 5,000 局；对随机策略胜率仅 11%。":
        "The first working model. DQN, random initialization, 5,000 games of training against the random policy; win rate against the random policy only 11%.",
    "MLP 超参数搜索":
        "MLP hyperparameter search",
    "4 月 26 日至 30 日，约 35 次训练，覆盖最短路奖励塑形、Double DQN、网络宽度和对手强度。末次训练 10,000 局，对随机策略胜率 5.5%，所有配置均无提升。旧系统未登记这些模型。":
        "Apr 26 to 30: about 35 trainings covering shortest-path reward shaping, Double DQN, network width and opponent strength. The last training ran 10,000 games, with a 5.5% win rate against the random policy; no configuration brought an improvement. The old system did not register these models.",
    "CNN · 随机对手":
        "CNN · random opponent",
    "首个 CNN，对随机策略训练 2,000 局。强度与随机策略相当。":
        "The first CNN, trained for 2,000 games against the random policy. As strong as the random policy.",
    "CNN · 混合对手":
        "CNN · mixed opponents",
    "对手配比为随机策略 80%、Minimax D1 20%，取训练峰值检查点。强度仍与随机策略相当。":
        "Opponent mix of 80% random policy and 20% Minimax D1; the checkpoint at the training peak. Still as strong as the random policy.",
    "CNN · 课程学习":
        "CNN · curriculum learning",
    "对手由随机策略逐级过渡到 Minimax。第 1,000 局达到峰值（即本检查点），继续训练后性能下降。":
        "Opponents move step by step from the random policy to Minimax. Peaked at game 1,000 (this checkpoint); performance declined with further training.",
    "CNN · Minimax 对手":
        "CNN · Minimax opponents",
    "课程学习，末段对手配比为 D1 80%、D2 20%。5 月最强 CNN，但对 Greedy 100 局仅胜 2 至 4 局。":
        "Curriculum learning, with a final opponent mix of 80% D1 and 20% D2. The strongest CNN of May, but it won only 2 to 4 of 100 games against Greedy.",
    "CNN · 5,000 局":
        "CNN · 5,000 games",
    "相同方案延长至 5,000 局，弱于 2,000 局检查点。":
        "The same recipe extended to 5,000 games; weaker than the 2,000-game checkpoint.",
    "5 月权重续训":
        "Continued training of May weights",
    "10 月 · CNN 修复":
        "Oct · CNN repair",
    "加载 5 月模型权重续训 300 局，对 Greedy 50 局全负。":
        "Loaded the weights of the May model and continued training for 300 games; lost all 50 games against Greedy.",
    "随机初始化重训":
        "Retraining from random initialization",
    "采用保守 DQN 配置，直接对 Greedy 训练 2,000 局，50 局全负。表明瓶颈在于缺乏高质量样本，而非奖励函数。":
        "A conservative DQN configuration trained directly against Greedy for 2,000 games; lost all 50 games. Shows that the bottleneck was the lack of high-quality samples, not the reward function.",
    "Greedy 示范学习":
        "Learning from Greedy demonstrations",
    "以 1,500 局 Greedy 对局作为示范数据。对 Greedy 胜率由接近 0 提升至约三分之一，首次验证示范学习有效。":
        "1,500 Greedy games as demonstration data. The win rate against Greedy rose from near 0 to about one third: the first evidence that learning from demonstrations works.",
    "示范后在线微调":
        "Online fine-tuning after demonstrations",
    "示范学习后在线对局 1,000 局，发生灾难性遗忘，50 局仅胜 3 局。":
        "1,000 online games after learning from demonstrations caused catastrophic forgetting: only 3 of 50 games won.",
    "示范保持微调":
        "Fine-tuning that keeps the demonstrations",
    "在线微调时持续混入示范数据。避免了遗忘，但无强度提升。":
        "Demonstration data kept mixed in during online fine-tuning. Forgetting was avoided, but strength did not improve.",
    "单级输出头":
        "Single-stage output head",
    "10 月 · 分层输出头":
        "Oct · two-stage output head",
    "分层输出头的对照组：直接在 209 个动作上输出。":
        "Control group of the two-stage output head: outputs directly over the 209 actions.",
    "分层输出头":
        "Two-stage output head",
    "先预测动作类型（走子或放墙），再预测具体动作。强度与对照组相同，且几乎不选择放墙。":
        "Predicts the action type (pawn move or wall) first, then the exact action. As strong as the control group, and it almost never places walls.",
    "单级输出头 · 在线微调":
        "Single-stage output head · online fine-tuning",
    "10 月 · 输出头在线微调":
        "Oct · online fine-tuning of the output heads",
    "对照组在线对局 1,000 局，无强度提升。":
        "The control group after 1,000 online games; no gain in strength.",
    "分层输出头 · 在线微调":
        "Two-stage output head · online fine-tuning",
    "分层输出头在线对局 1,000 局，无强度提升。":
        "The two-stage output head after 1,000 online games; no gain in strength.",
    "5 月 CNN + Greedy 示范":
        "May CNN + Greedy demonstrations",
    "5 月模型经 Greedy 示范学习后，对 Greedy 胜率由 4% 升至 32%，三个随机种子结论一致。随机初始化可达到相同强度，旧权重无迁移价值。":
        "After learning from Greedy demonstrations, the May model's win rate against Greedy rose from 4% to 32%, consistently over three random seeds. Random initialization reaches the same strength: the old weights have no transfer value.",
    "D1 示范 + DQN":
        "D1 demonstrations + DQN",
    "10 月 · Minimax 示范 + DQN":
        "Oct · Minimax demonstrations + DQN",
    "在线对局并以 D1 动作作为示范，DQN 更新。明显弱于 Greedy 示范学习。":
        "Online games with D1's actions as demonstrations, DQN updates. Clearly weaker than learning from Greedy demonstrations.",
    "D2 示范 + DQN":
        "D2 demonstrations + DQN",
    "教师替换为 D2，强度仍然很低。表明瓶颈在于 DQN 更新方式，而非教师强度。":
        "With D2 as the teacher, strength stays very low. Shows that the bottleneck is the DQN update, not the strength of the teacher.",
    "克隆 Minimax D1":
        "Cloning Minimax D1",
    "10 月 · 克隆教师":
        "Oct · cloning teachers",
    "放弃 DQN，改用交叉熵直接拟合 D1 在 12 万个局面上的动作。":
        "DQN abandoned; cross-entropy fitted directly to D1's actions on 120,000 positions.",
    "克隆 Minimax D2":
        "Cloning Minimax D2",
    "转折点":
        "Turning point",
    "相同局面，标签替换为 D2 动作。首次超越 Greedy，三个随机种子结论一致；此后小网络主线均以其为起点。":
        "The same positions, labelled with D2's actions. The first model to beat Greedy, consistently over three random seeds; every later small network starts from it.",
    "结构 A · 三层卷积":
        "Architecture A · three conv layers",
    "10 月 · 网络结构":
        "Oct · network architecture",
    "相同 D2 数据下的四种网络结构对照。三个随机种子 Elo 1594–1637。四种结构无显著差异，表明当时的瓶颈是数据而非网络。":
        "Four network architectures compared on the same D2 data. Elo 1594–1637 over three random seeds. No significant difference between the four: at that time the bottleneck was the data, not the network.",
    "结构 B · 六层卷积":
        "Architecture B · six conv layers",
    "深度加倍，参数量不变。三个随机种子 Elo 1621–1631，与结构 A 无显著差异。":
        "Twice the depth, the same number of parameters. Elo 1621–1631 over three random seeds; no significant difference from architecture A.",
    "结构 C · 残差":
        "Architecture C · residual",
    "结构 B 增加残差连接。三个随机种子 Elo 1606–1619，与结构 A 无显著差异。":
        "Architecture B with residual connections. Elo 1606–1619 over three random seeds; no significant difference from architecture A.",
    "结构 D · 加宽":
        "Architecture D · wider",
    "参数量为结构 A 的 3.4 倍。三个随机种子 Elo 1563–1615，与结构 A 无显著差异。":
        "3.4 times the parameters of architecture A. Elo 1563–1615 over three random seeds; no significant difference from architecture A.",
    "10 月 · 克隆后的强化微调":
        "Oct · RL fine-tuning after cloning",
    "学生采样，D2 逐局面标注动作。无强度提升。":
        "The student samples positions and D2 labels the action of each one. No gain in strength.",
    "PPO · Greedy 对手":
        "PPO · Greedy opponent",
    "对 Greedy 进行 4,096 局 PPO 训练，无可测变化。":
        "4,096 games of PPO training against Greedy; no measurable change.",
    "PPO + 克隆正则":
        "PPO + cloning regularization",
    "PPO 目标叠加 D2 交叉熵项。差异在误差范围内。":
        "A D2 cross-entropy term added to the PPO objective. The difference is within the error.",
    "PPO · 自博弈":
        "PPO · self-play",
    "以历史版本为对手。性能显著下降。":
        "Earlier versions as opponents. Performance declined significantly.",
    "DDQN · 卷积层迁移":
        "DDQN · transferred conv layers",
    "仅迁移克隆模型的卷积层，其余层以 DDQN 重新训练。800 局全负。":
        "Only the conv layers of the cloned model were transferred; the remaining layers were retrained with DDQN. Lost all 800 games.",
    "PPO · 随机初始化":
        "PPO · random initialization",
    "对照组：相同 PPO 配置，随机初始化。800 局全负。":
        "Control group: the same PPO configuration, randomly initialized. Lost all 800 games.",
    "DDQN · 随机初始化":
        "DDQN · random initialization",
    "对照组：相同 DDQN 配置，随机初始化。800 局全负。":
        "Control group: the same DDQN configuration, randomly initialized. Lost all 800 games.",
    "奖励 A · 终局胜负":
        "Reward A · win or loss",
    "10 月 · PPO 奖励塑形":
        "Oct · PPO reward shaping",
    "四种奖励函数的对照，A 仅使用终局胜负。四者无可靠差异，该方向终止。":
        "Four reward functions compared; A uses only the final win or loss. No reliable difference between the four; this direction was stopped.",
    "奖励 B · 己方最短路":
        "Reward B · own shortest path",
    "增加己方最短路缩短奖励。与 A 无可靠差异。":
        "Adds a reward for shortening the own shortest path. No reliable difference from A.",
    "奖励 C · 最短路差":
        "Reward C · shortest-path difference",
    "增加双方最短路之差奖励。与 A 无可靠差异。":
        "Adds a reward for the difference between both shortest paths. No reliable difference from A.",
    "奖励 D · B + C":
        "Reward D · B + C",
    "同时使用 B 和 C。与 A 无可靠差异。":
        "Uses B and C together. No reliable difference from A.",
    "首个价值头":
        "First value head",
    "为克隆模型增加价值头以支持搜索。模拟次数由 50 增至 200 时强度基本不变，表明价值估计质量不足。":
        "A value head added to the cloned model to support search. Strength barely changed when simulations rose from 50 to 200: the value estimates were not good enough.",
    "小规模 AlphaZero":
        "Small-scale AlphaZero",
    "PUCT 50 自博弈 2,000 局，联合训练策略与价值。弱于起点：搜索深度不足，教师不强于学生。":
        "2,000 games of PUCT 50 self-play, training policy and value jointly. Weaker than the starting point: the search was too shallow, and the teacher was not stronger than the student.",
    "价值头 · 4 倍数据":
        "Value head · 4× data",
    "12-07 · 价值头容量与数据量":
        "12-07 · value head capacity and data",
    "训练对局由 1,024 局增至 4,096 局。模拟次数 50 至 200 之间强度仍无提升。":
        "Training games increased from 1,024 to 4,096. Still no gain in strength between 50 and 200 simulations.",
    "价值头 · 开局随机化":
        "Value head · randomized openings",
    "开局随机步数由 24 增至 48，无改善。":
        "Random opening moves increased from 24 to 48; no improvement.",
    "价值头 · 隐藏层":
        "Value head · hidden layer",
    "价值头增加 128 维隐藏层，无改善。":
        "A 128-unit hidden layer added to the value head; no improvement.",
    "价值头 · 卷积特征":
        "Value head · conv features",
    "价值头直接读取卷积特征，无改善。表明瓶颈不在容量。":
        "The value head reads the conv features directly; no improvement. Shows that the bottleneck is not capacity.",
    "价值头 · 最短路特征":
        "Value head · shortest-path features",
    "12-08 · 最短路特征":
        "12-08 · shortest-path features",
    "价值头仅输入 6 维特征：双方最短路长度与剩余墙数。搜索首次产生显著增益：PUCT 400 较无搜索提升 340 Elo。":
        "The value head takes only 6 features: both shortest-path lengths and both wall counts. Search brought a significant gain for the first time: PUCT 400 is 340 Elo stronger than no search.",
    "价值头 · 最短路 + 隐藏层":
        "Value head · shortest path + hidden layer",
    "6 维特征叠加网络隐藏层。与仅用 6 维特征无可靠差异，故采用更简单的方案。":
        "The 6 features combined with the network's hidden layer. No reliable difference from the 6 features alone, so the simpler design was kept.",
    "价值头 · 最短路 + 卷积":
        "Value head · shortest path + conv",
    "6 维特征叠加卷积特征，无进一步提升。":
        "The 6 features combined with the conv features; no further gain.",
    "搜索蒸馏 · 第 1 轮":
        "Search distillation · round 1",
    "以 PUCT 200 的访问次数分布作为策略目标。":
        "The visit-count distribution of PUCT 200 as the policy target.",
    "搜索蒸馏 · 第 2 轮":
        "Search distillation · round 2",
    "相同方案迭代一轮，提升可忽略：输入不含距离信息，网络无法进一步拟合。":
        "The same recipe for one more round; negligible gain: without distance information in the input, the network could not fit any further.",
    "7 平面输入（对照）":
        "7-plane input (control)",
    "12-09 · 距离特征平面":
        "12-09 · distance feature planes",
    "距离特征平面的对照组：相同对局，输入不变。":
        "Control group of the distance feature planes: the same games, the input unchanged.",
    "11 平面输入":
        "11-plane input",
    "输入由 7 个平面扩展至 11 个，新增双方到目标的距离与最短路平面。后续模型均采用该输入。":
        "The input extended from 7 to 11 planes, adding both players' distances to the goal and shortest-path planes. Every later model uses this input.",
    "PUCT 教师 · 第 1 轮":
        "PUCT teacher · round 1",
    "12-10 · PUCT / Gumbel 教师":
        "12-10 · PUCT / Gumbel teachers",
    "同一批局面分别由 PUCT 100 与 Gumbel 100 标注，各训练一个学生。本模型使用 PUCT 目标。":
        "The same positions labelled by PUCT 100 and by Gumbel 100, one student trained on each. This model uses the PUCT targets.",
    "Gumbel 教师 · 第 1 轮":
        "Gumbel teacher · round 1",
    "使用 Gumbel 目标。在低模拟次数下，Gumbel 教师优于 PUCT。":
        "Uses the Gumbel targets. At low simulation counts the Gumbel teacher is better than PUCT.",
    "PUCT 教师 · 第 2 轮":
        "PUCT teacher · round 2",
    "12-11 · PUCT / Gumbel 教师":
        "12-11 · PUCT / Gumbel teachers",
    "以上一轮 Gumbel 学生为起点重复对照。两种教师无显著差异。":
        "The comparison repeated, starting from the Gumbel student of the previous round. No significant difference between the two teachers.",
    "Gumbel 教师 · 第 2 轮":
        "Gumbel teacher · round 2",
    "两种教师无显著差异，选用本模型进入下一轮。":
        "No significant difference between the two teachers; this model was chosen for the next round.",
    "PUCT 教师 · 第 3 轮":
        "PUCT teacher · round 3",
    "12-12 第 3 轮 · PUCT / Gumbel 教师":
        "12-12 round 3 · PUCT / Gumbel teachers",
    "教师模拟次数增至 200。较上一轮无提升。":
        "Teacher simulations increased to 200. No gain over the previous round.",
    "Gumbel 教师 · 第 3 轮":
        "Gumbel teacher · round 3",
    "未单独评测，直接作为第 4 轮价值头的主干。":
        "Not evaluated on its own; used directly as the trunk of the round-4 value head.",
    "价值头 · 第 4 轮":
        "Value head · round 4",
    "策略冻结，以 4,096 局搜索对局重新训练价值头。PUCT 400 达到 Elo 2119。":
        "Policy frozen; value head retrained on 4,096 search games. PUCT 400 reaches Elo 2119.",
    "12-12 第 4 轮 · PUCT / Gumbel 教师":
        "12-12 round 4 · PUCT / Gumbel teachers",
    "前代最优":
        "Previous best",
    "旧系统最终的最优模型，小网络最佳结果。无搜索时与 D2 持平，PUCT 400 达到 Elo 2146。":
        "The final best model of the old system, the best result of the small networks. Even with D2 without search; PUCT 400 reaches Elo 2146.",
    "Gumbel 教师 · 第 4 轮":
        "Gumbel teacher · round 4",
    "仅有验证集指标，无对弈评测。":
        "Validation metrics only; no evaluation by play.",
    "价值头 · 第 5 轮":
        "Value head · round 5",
    "以评测对局的中盘局面为起点生成训练数据。搜索强度无提升，但曾为大网络数据提供价值估计。":
        "Training data generated from middle-game positions of evaluation games. No gain in search strength, but it provided value estimates for the data of the large networks.",
    "7 种蒸馏目标":
        "7 distillation targets",
    "相同数据下比较 7 种设置：目标温度、仅学习搜索修正动作的局面、学习率。验证集指标基本相同，故未进行对弈评测，表明小网络容量已饱和。":
        "7 settings compared on the same data: target temperature, learning only from positions where the search changed the move, learning rate. Validation metrics were nearly identical, so no evaluation by play was run: the capacity of the small network was saturated.",
    "518e 结构 · 随机初始化":
        "518e architecture · random initialization",
    "12-13 · 网络容量":
        "12-13 · network capacity",
    "结构与数据同 518e，随机初始化。强度与 518e 相当，表明历史权重并非必要。":
        "The architecture and data of 518e, randomly initialized. As strong as 518e: the earlier weights are not needed.",
    "6 个残差块，64 通道，无全局池化。":
        "6 residual blocks, 64 channels, no global pooling.",
    "ResNet 6×64 + 全局池化":
        "ResNet 6×64 + global pooling",
    "增加全局池化，使每个位置可获取全盘信息。":
        "Global pooling added, so that every location can see the whole board.",
    "10 个残差块，96 通道，含全局池化。":
        "10 residual blocks, 96 channels, with global pooling.",
    "相同数据下强于 518e，首次证明网络容量有效；但增益受随机种子影响：三次训练对 D2 胜率约 55%–61%，518e 约 51%。数据集 N1 由其对弈生成。":
        "Stronger than 518e on the same data, the first evidence that network capacity matters; but the gain depends on the random seed: three trainings won about 55%–61% against D2, 518e about 51%. Data set N1 was generated from its games.",
    "仅策略头":
        "Policy head only",
    "12-13 · 训练方案":
        "12-13 · training recipe",
    "学习率余弦退火，权重取 EMA。":
        "Cosine learning-rate annealing, EMA of the weights.",
    "策略 + 价值联合训练":
        "Joint policy and value training",
    "联合训练价值头，策略强度未受影响。":
        "Value head trained jointly; the policy's strength was not affected.",
    "全部 5 轮历史数据":
        "All 5 rounds of earlier data",
    "数据量增至 2.2 倍，但早期教师较弱，性能下降。":
        "2.2 times the data, but the early teachers were weaker; performance declined.",
    "困难局面过采样":
        "Oversampling hard positions",
    "对搜索修正动作的局面提高采样概率。与基准方案无显著差异。数据集 N2 由其对弈生成。":
        "Positions where the search changed the move are drawn more often. No significant difference from the baseline recipe. Data set N2 was generated from its games.",
    "基准方案复现":
        "Baseline recipe reproduced",
    "ResNet 15×128 以另外两个随机种子重新训练（恒定学习率、无 EMA），用于估计随机种子的影响。":
        "ResNet 15×128 retrained with two more random seeds (constant learning rate, no EMA) to estimate the effect of the random seed.",
    "12-13 · 加入数据集 N1":
        "12-13 · adding data set N1",
    "由 518e + PUCT 400 标注大网络的对局。单步提升约 70 Elo，两个随机种子结论一致。":
        "Games of the large network labelled by 518e + PUCT 400. A gain of about 70 Elo in one step, consistently over two random seeds.",
    "N1 · 518e 结构":
        "N1 · 518e architecture",
    "相同数据，网络规模与 518e 相同。":
        "The same data, with a network the size of 518e.",
    "相同数据，6 个残差块。":
        "The same data, 6 residual blocks.",
    "N1 · 加权采样":
        "N1 · weighted sampling",
    "N1 采样权重 3 倍，并对困难局面过采样。无搜索时与基准方案无显著差异；PUCT 100 达到 Elo 2210。":
        "N1 drawn with 3 times the weight, and hard positions oversampled. Without search no significant difference from the baseline recipe; PUCT 100 reaches Elo 2210.",
    "12-13 · 加入数据集 N2":
        "12-13 · adding data set N2",
    "无搜索对 D2 胜率 70%。后续作为 N3、N4 的标注教师。":
        "Win rate against D2 without search 70%. Later the labelling teacher of N3 and N4.",
    "N2 · 加权采样":
        "N2 · weighted sampling",
    "N2 采样权重 2 倍，并对困难局面过采样。无进一步提升。":
        "N2 drawn with 2 times the weight, and hard positions oversampled. No further gain.",
    "参数量为 15×128 的 2.6 倍，数据相同，无进一步提升：当前瓶颈为数据量。数据集 N4 由其对弈生成。":
        "2.6 times the parameters of 15×128 on the same data; no further gain: the bottleneck now is the amount of data. Data set N4 was generated from its games.",
    "12-13 · 加入数据集 N3":
        "12-13 · adding data set N3",
    "N3 由 w4a 标注。":
        "N3 was labelled by w4a.",
    "仅用 N1–N3":
        "N1–N3 only",
    "仅使用 N1、N2、N3，剔除小网络时期数据。数据量减半，强度不变。":
        "Only N1, N2 and N3, without the data of the small-network period. Half the data, the same strength.",
    "数据集 R3、R4、N1–N3，网络规模 20×192。训练已完成；据实验报告，无搜索强度与 15×128 相当。":
        "Data sets R3, R4, N1–N3, network size 20×192. Training finished; according to the experiment report, as strong as 15×128 without search.",
    "12-13 · 加入数据集 N4":
        "12-13 · adding data set N4",
    "导入的是第 12 个 epoch 的中间权重，无对弈评测。据实验报告，最终权重无搜索对 D2 胜率 78.2%。":
        "The imported weights are the intermediate ones of epoch 12, not evaluated by play. According to the experiment report, the final weights win 78.2% against D2 without search.",
    "全部数据集 R3、R4、N1–N4，ResNet 20×192。据实验报告，gate-v4 验收（各 600 局）无搜索对 D2 胜率 76.8%，对 D3 65.2%。":
        "All data sets R3, R4, N1–N4, ResNet 20×192. According to the experiment report, the gate-v4 acceptance test (600 games each) gives a win rate without search of 76.8% against D2 and 65.2% against D3.",
    "Greedy 示范数据使对 Greedy 胜率由 0 升至 33.5%；权重续训、随机初始化重训与在线微调均无提升。":
        "Greedy demonstration data raised the win rate against Greedy from 0 to 33.5%; continued training of the weights, retraining from random initialization and online fine-tuning brought no gain.",
    "分层输出头与单级输出头强度相同（对 Greedy 均为 38%），且几乎不选择放墙。":
        "The two-stage and the single-stage output head are equally strong (38% against Greedy each), and the former almost never places walls.",
    "在线对局 1,000 局后，两种输出头均无提升。":
        "After 1,000 online games, neither output head improved.",
    "以 D1 或 D2 动作作为 DQN 示范，对 Greedy 胜率仅 10%–15%，弱于 Greedy 示范学习。":
        "With D1's or D2's actions as DQN demonstrations, the win rate against Greedy is only 10%–15%, weaker than learning from Greedy demonstrations.",
    "直接拟合 D2 动作首次超越 Greedy（胜率 59.1%），拟合 D1 仅 32.6%。":
        "Fitting D2's actions directly beat Greedy for the first time (59.1% win rate); fitting D1 reached only 32.6%.",
    "加深、残差与加宽均未优于三层卷积，当时的瓶颈为数据。":
        "Neither a deeper, a residual nor a wider network was better than three conv layers; at that time the bottleneck was the data.",
    "7 种强化微调方案均未可靠优于起点，自博弈 PPO 显著退化。":
        "None of the 7 RL fine-tuning recipes was reliably better than the starting point; self-play PPO degraded significantly.",
    "四种奖励函数之间无可靠差异。":
        "No reliable difference between the four reward functions.",
    "4 倍数据、开局随机化与更大的价值头均未带来搜索增益。":
        "Neither 4× data, randomized openings nor a larger value head brought a gain from search.",
    "最短路特征使搜索首次产生显著增益；叠加网络特征无进一步收益。":
        "Shortest-path features made search bring a significant gain for the first time; adding network features gave no further benefit.",
    "输入加入距离特征平面后，无搜索强度提升。":
        "Adding distance feature planes to the input did not increase strength without search.",
    "两种教师均使学生显著提升；低模拟次数下 Gumbel 教师更优。":
        "Both teachers improved the student significantly; at low simulation counts the Gumbel teacher is better.",
    "继续迭代一轮仍有显著提升；两种教师之间无显著差异。":
        "One more round still brought a significant gain; no significant difference between the two teachers.",
    "教师模拟次数增至 200，较上一轮无显著提升。":
        "Teacher simulations increased to 200; no significant gain over the previous round.",
    "得到小网络时期的最优模型 518e，无搜索时与 Minimax D2 持平；Gumbel 教师组未进行对弈评测。":
        "Produced 518e, the best model of the small-network period, even with Minimax D2 without search; the Gumbel teacher group was not evaluated by play.",
    "扩大网络有增益，但幅度受随机种子影响；518e 的结构随机初始化即可达到相同强度。":
        "A larger network helps, but how much depends on the random seed; the 518e architecture reaches the same strength from random initialization.",
    "学习率退火、联合训练价值头与困难局面过采样均未优于基准方案；加入早期弱教师数据使强度下降。":
        "Neither learning-rate annealing, joint training of the value head nor oversampling hard positions was better than the baseline recipe; adding the data of early, weaker teachers reduced strength.",
    "加入由 518e + PUCT 400 标注的大网络对局后，强度显著提升。":
        "Adding games of the large network labelled by 518e + PUCT 400 increased strength significantly.",
    "单轮提升未达到显著水平；加权采样与更大的网络无额外收益。":
        "The gain of one round was not significant; weighted sampling and a larger network brought nothing more.",
    "由 w4a 标注的数据带来显著提升；剔除小网络时期数据后强度不变。":
        "Data labelled by w4a brought a significant gain; without the data of the small-network period, strength stayed the same.",
    "加入 w5big 对弈、w4a 标注的 11.5 万个局面后，无搜索对 D2 胜率由 73.9% 升至 78.6%（15×128）与 81.8%（20×192）：开发开局 1,400 局，误差约 ±2.5，数据取自实验报告，棋局未导入。":
        "After adding 115,000 positions from games of w5big labelled by w4a, the win rate against D2 without search rose from 73.9% to 78.6% (15×128) and 81.8% (20×192): 1,400 games on development openings, error about ±2.5; figures from the experiment report, the games were not imported.",
    "大规模残差网络":
        "Large residual networks",
    "扩大网络容量并增加搜索标注数据，可将无搜索强度提升到什么程度？":
        "How far can larger networks and more search-labelled data raise the strength without search?",
    "主要增益来自较强网络生成、经搜索标注的新数据；数据量不变时，继续扩大网络无额外提升。":
        "The main gain comes from new data generated by stronger networks and labelled by search; with the same amount of data, a still larger network brings nothing more.",
    "网络容量研究":
        "Network capacity study",
    "在相同数据下，扩大网络能否提升无搜索强度？":
        "Does a larger network raise the strength without search on the same data?",
    "扩大网络有增益，但幅度受随机种子影响：ResNet 15×128 的三次训练对 D2 胜率约 55%–61%，518e 约 51%。518e 的结构随机初始化即可达到相同强度。":
        "A larger network helps, but how much depends on the random seed: three trainings of ResNet 15×128 won about 55%–61% against D2, 518e about 51%. The 518e architecture reaches the same strength from random initialization.",
    "最短路价值头与搜索蒸馏":
        "Shortest-path value head and search distillation",
    "可靠的价值头与搜索蒸馏能否使无搜索网络达到 Minimax D2 的强度？":
        "Can a reliable value head and search distillation bring a network without search to the strength of Minimax D2?",
    "最短路特征使搜索首次产生显著增益；四轮蒸馏后，无搜索强度与 D2 持平。":
        "Shortest-path features made search bring a significant gain for the first time; after four rounds of distillation, the strength without search equals D2.",
    "Elo 标定":
        "Elo calibration",
    "各模型与 Minimax 在统一标尺下的强度如何？":
        "How strong are the models and Minimax on one common scale?",
    "价值头容量与数据量":
        "Value head capacity and data",
    "搜索无增益是否源于价值头容量或训练数据不足？":
        "Is the missing gain from search due to the capacity of the value head or too little training data?",
    "4 倍训练数据与更大的价值头均未改善搜索增益，瓶颈在于网络缺少距离信息。":
        "Neither 4× training data nor a larger value head improved the gain from search; the bottleneck is that the network lacks distance information.",
    "平台验收 · 模型生命周期":
        "Platform acceptance · model lifecycle",
    "平台验收 · 在线检查":
        "Platform acceptance · online checks",
    "平台验收 · 作业系统":
        "Platform acceptance · job system",
    "PPO 奖励塑形":
        "PPO reward shaping",
    "最短路奖励塑形能否提升 PPO 微调效果？":
        "Can shortest-path reward shaping improve PPO fine-tuning?",
    "四种奖励函数之间无可靠差异，该方向终止。":
        "No reliable difference between the four reward functions; this direction was stopped.",
    "早期 DQN 实验":
        "Early DQN experiments",
    "随机初始化的 DQN 能否学会对弈？":
        "Can DQN learn to play from random initialization?",
    "随机初始化的 DQN 未能学会对弈，MLP 与 CNN 的强度均接近随机策略。":
        "DQN did not learn to play from random initialization; both MLP and CNN stayed close to the random policy.",
    "网络结构对照":
        "Network architecture comparison",
    "在相同 D2 数据下，加深、加宽或残差结构是否更强？":
        "On the same D2 data, is a deeper, wider or residual architecture stronger?",
    "四种结构（各 3 个随机种子）强度无显著差异，当时的瓶颈为数据。":
        "No significant difference in strength between the four architectures (3 random seeds each); at that time the bottleneck was the data.",
    "浅层 PUCT 自博弈能否提升克隆模型？":
        "Can shallow PUCT self-play improve the cloned model?",
    "价值估计质量不足，自博弈训练后的模型弱于起点。":
        "The value estimates were not good enough; after self-play training the model was weaker than the starting point.",
    "克隆后强化微调":
        "RL fine-tuning after cloning",
    "强化学习能否进一步提升 D2 克隆模型？":
        "Can reinforcement learning improve the D2 clone further?",
    "DAgger 与 PPO 无可靠提升，自博弈 PPO 显著退化。":
        "DAgger and PPO brought no reliable gain; self-play PPO degraded significantly.",
    "Minimax 行为克隆":
        "Minimax behavior cloning",
    "直接拟合 Minimax 动作是否优于 DQN？":
        "Is fitting Minimax's actions directly better than DQN?",
    "D2 克隆模型首次超越 Greedy，成为后续小网络的起点。":
        "The D2 clone beat Greedy for the first time and became the starting point of the later small networks.",
    "Minimax 示范 + DQN":
        "Minimax demonstrations + DQN",
    "更强的示范教师能否改善 DQN？":
        "Can a stronger demonstration teacher improve DQN?",
    "教师由 D1 增强至 D2 后，DQN 强度仍然较低：瓶颈在于更新方式，而非教师强度。":
        "With the teacher strengthened from D1 to D2, DQN stayed weak: the bottleneck is the update method, not the strength of the teacher.",
    "5 月模型示范学习":
        "Demonstration learning of the May models",
    "5 月模型的权重是否具有迁移价值？":
        "Do the weights of the May models have transfer value?",
    "5 月权重无迁移价值：示范学习后的强度与随机初始化相同。":
        "The May weights have no transfer value: after learning from demonstrations they are as strong as random initialization.",
    "输出头在线微调":
        "Online fine-tuning of the output heads",
    "在线对局能否进一步提升两种输出头？":
        "Can online games improve either output head further?",
    "两种输出头在线对局 1,000 局后均无提升。":
        "Neither output head improved after 1,000 online games.",
    "先预测动作类型、再预测具体动作是否更优？":
        "Is predicting the action type first and then the exact action better?",
    "分层输出头与单级输出头强度相同，且几乎不选择放墙。":
        "The two-stage and the single-stage output head are equally strong, and the former almost never places walls.",
    "CNN 训练修复":
        "CNN training repair",
    "5 月 CNN 强度低下的原因是什么？":
        "Why were the May CNNs so weak?",
    "主因是缺乏高质量样本：引入 Greedy 示范后，对 Greedy 胜率由接近 0 升至约三分之一。":
        "Mainly the lack of high-quality samples: with Greedy demonstrations, the win rate against Greedy rose from near 0 to about one third.",
    "早期循环赛":
        "Early round robin",
    "旧模型清点与基线评测":
        "Inventory of old models and baseline evaluations",
}


def english(text):
    """The English of a text of cards.py; None (the Chinese is shown) for a text that is not here."""
    return None if text is None else ENGLISH.get(text)
