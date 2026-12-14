"""The roadmap's structure: the models are its nodes, the directions of experiment its branches. Only the structure is
written here, and a summary where the comparisons' own conclusions do not say it; everything shown about a model or a
direction is drawn from the records by the same template for all of them.

A stage: Chinese and English name, a band of the map.
A model: its name in the records and the stage it belongs to. On the map it carries the title of its card in the tree.
A direction: id, the model it starts from (None: from nothing), the model it led to (None: it led nowhere), Chinese and
English title, verdict ('works': it led to a better model; 'dead': it did not; 'open': not settled), the comparisons
of the tree it consists of (their ids), more trainings (their names, or ALL_MLP) and, where the conclusion of its first
comparison is not the summary, a Chinese and English summary.
"""

ALL_MLP = 'all-mlp'  # every MLP training of at least 1,000 games

STAGES = [('DQN 强化学习', 'DQN reinforcement learning'), ('示范与模仿', 'Demonstrations and imitation'),
          ('价值头与搜索蒸馏', 'Value heads and search distillation'), ('大网络', 'Large networks')]

R3 = 'az-r3-'
MODELS = [
    dict(name='mlp_stable', stage=0), dict(name='cnn_random_2k', stage=0), dict(name='cnn_observation_2k', stage=0),
    dict(name='cnn_repair_demo_update002000', stage=1), dict(name='cnn_policy_d2_2k_update012000', stage=1), dict(name='cnn_az_calibrated_ep01024', stage=2),
    dict(name=R3 + 'value-path-mlp_ep04096', stage=2), dict(name=R3 + 'distill-pmlp200_ep04096-lr1e-4', stage=2),
    dict(name=R3 + 'distill-distance-planes_ep04096-dist-lr3e-4', stage=2), dict(name=R3 + 'gumbel-targets-sim100_ep04096-gumbel-lr1e-4', stage=2),
    dict(name=R3 + 'gumbel-targets-iter2_ep04096-gumbel-lr1e-4', stage=2), dict(name=R3 + 'gumbel-targets-iter3-sim200_ep04096-gumbel-lr1e-4', stage=2),
    dict(name=R3 + 'value-round4-search-games_ep04096', stage=2), dict(name=R3 + 'policy-round4-sim200_ep04096-puct-lr3e-4', stage=2),
    dict(name='capacity res15x128-pool', stage=3), dict(name='w3a', stage=3), dict(name='w4a', stage=3), dict(name='w6a', stage=3), dict(name='w8big', stage=3),
]


def _d(id, source, target, title, verdict, branches=(), runs=(), summary=None):
    return dict(id=id, source=source, target=target, title=title, verdict=verdict, branches=list(branches), runs=runs, summary=summary)


DIRECTIONS = [
    _d('dqn-mlp', None, 'mlp_stable', ('MLP + DQN', 'MLP + DQN'), 'works', ['fcd72c91c9c088117ac1197f9f0b6cd34498a467fb464c95b9701851248e0b84', 'dqn_double_dqn_distance_delta_w004_10k_001'], ALL_MLP,
       ('24 次训练，结束时对随机策略胜率最高 11%。', 'In 24 trainings the best win rate against Random at the end was 11%.')),
    _d('mlp-wider', 'mlp_stable', None, ('加大 MLP', 'A larger MLP'), 'dead', [], ['dqn_mlp256x2_1k_001', 'dqn_mlp512x2_1k_001', 'dqn_mlp512x512x256_1k_001'],
       ('参数量增加到 3 倍，对随机策略胜率没有提高。', 'Three times the parameters did not raise the win rate against Random.')),
    _d('cnn', 'mlp_stable', 'cnn_random_2k', ('改用 CNN', 'Switch to a CNN'), 'works', ['bad4bfeb424967cbfa17712cf8058c0f91816c1c369d50569d48c5dbee8080e8'],
       ['dqn_double_dqn_distance_delta_w004_2k_001', 'dqn_cnn_distance_delta_w004_random_2k_001'],
       ('训练方法相同，对随机策略胜率从 6% 升到 65%。', 'Trained the same way, the win rate against Random rose from 6% to 65%.')),
    _d('cnn-opponents', 'cnn_random_2k', 'cnn_observation_2k', ('更强的训练对手', 'Stronger training opponents'), 'works',
       ['709bb3cd4d5d525c283ca4cc88d490906cdd6fd6820b82b65955d6fab3b81427', '41da81f7aa058f0806db379d1b0b4af9467b181c824f4f4230c5528c3cfa56c9',
        'd823125353ffb5e902ddbfba8d6086b88c87354375839682783fd38c86e0abcf', '668e1ce569f4ba970c236d12c493f623aed3e52fb5d795a889d23e2f11f19568'],
       summary=('对手由随机策略逐步换成 Minimax 后 Elo 提高，但对 Greedy 仍只胜 2%–4%。', 'Moving from Random to Minimax opponents raised the Elo, but it still won only 2–4% against Greedy.')),
    _d('greedy-demo', 'cnn_observation_2k', 'cnn_repair_demo_update002000', ('Greedy 示范', 'Greedy demonstrations'), 'works',
       ['10 月 · CNN 修复', '941b72b2990f09bcb7562288204b9fba5f0890fac9cc1b544e381fbf04619384']),
    _d('heads', 'cnn_repair_demo_update002000', None, ('分层输出头', 'A two-stage output head'), 'dead', ['10 月 · 分层输出头', '10 月 · 输出头在线微调'],
       summary=('分层输出头与单级输出头强度相同；两者在线微调后均无提升。', 'The two-stage head plays as well as the single one; online fine-tuning improved neither.')),
    _d('minimax-demo', 'cnn_repair_demo_update002000', None, ('Minimax 示范 + DQN', 'Minimax demonstrations + DQN'), 'dead', ['10 月 · Minimax 示范 + DQN']),
    _d('clone', 'cnn_repair_demo_update002000', 'cnn_policy_d2_2k_update012000', ('克隆 Minimax', 'Clone Minimax'), 'works', ['10 月 · 克隆教师']),
    _d('rl-finetune', 'cnn_policy_d2_2k_update012000', None, ('克隆后强化微调', 'Reinforcement after cloning'), 'dead', ['10 月 · 克隆后的强化微调', '10 月 · PPO 奖励塑形'],
       summary=('7 种强化微调方案和 4 种奖励函数均未可靠优于起点。', 'Neither 7 ways of reinforcement fine-tuning nor 4 reward functions were reliably better than the start.')),
    _d('architecture', 'cnn_policy_d2_2k_update012000', None, ('更深或更宽的网络', 'Deeper or wider networks'), 'dead', ['10 月 · 网络结构']),
    _d('first-value', 'cnn_policy_d2_2k_update012000', 'cnn_az_calibrated_ep01024', ('加价值头', 'Add a value head'), 'works', ['2b82d2d8a8e2d7a80255321c2b798a8f47cc0f45935982a76a18a649ce516fb5']),
    _d('small-az', 'cnn_az_calibrated_ep01024', None, ('小规模 AlphaZero', 'Small AlphaZero'), 'dead', ['c808a38d91d313a6b7819da5f4718e2a2d01f223241d1115a6d454218228da3e']),
    _d('value-data', 'cnn_policy_d2_2k_update012000', None, ('价值头的数据与容量', 'Data and size of the value head'), 'dead', ['12-07 · 价值头容量与数据量']),
    _d('path-value', 'cnn_policy_d2_2k_update012000', R3 + 'value-path-mlp_ep04096', ('最短路特征', 'Shortest-path features'), 'works', ['12-08 · 最短路特征']),
    _d('distill', R3 + 'value-path-mlp_ep04096', R3 + 'distill-pmlp200_ep04096-lr1e-4', ('搜索蒸馏', 'Search distillation'), 'works', ['5b735cdffb5f47e2716b23e42953cfbc355a085f15f50a661933d31c651d2ef6']),
    _d('distill-again', R3 + 'distill-pmlp200_ep04096-lr1e-4', None, ('再蒸馏一轮', 'Another round'), 'dead', ['1bc98000c940ea9e1e2a9f2762a3002313287dde972777899f28c7c4b1810dcd']),
    _d('planes', R3 + 'distill-pmlp200_ep04096-lr1e-4', R3 + 'distill-distance-planes_ep04096-dist-lr3e-4', ('距离特征平面', 'Distance planes'), 'works', ['12-09 · 距离特征平面']),
    _d('teacher-1', R3 + 'distill-distance-planes_ep04096-dist-lr3e-4', R3 + 'gumbel-targets-sim100_ep04096-gumbel-lr1e-4', ('PUCT / Gumbel 教师', 'PUCT / Gumbel teachers'), 'works', ['12-10 · PUCT / Gumbel 教师']),
    _d('teacher-2', R3 + 'gumbel-targets-sim100_ep04096-gumbel-lr1e-4', R3 + 'gumbel-targets-iter2_ep04096-gumbel-lr1e-4', ('第 2 轮', 'Round 2'), 'works', ['12-11 · PUCT / Gumbel 教师']),
    _d('teacher-3', R3 + 'gumbel-targets-iter2_ep04096-gumbel-lr1e-4', R3 + 'gumbel-targets-iter3-sim200_ep04096-gumbel-lr1e-4', ('第 3 轮', 'Round 3'), 'works', ['12-12 第 3 轮 · PUCT / Gumbel 教师']),
    _d('value-4', R3 + 'gumbel-targets-iter3-sim200_ep04096-gumbel-lr1e-4', R3 + 'value-round4-search-games_ep04096', ('重训价值头', 'Retrain the value head'), 'works', ['8bae41107ff7774a962774ada30fc9155dd4cde2608255a91c5466061fe09e12']),
    _d('targets', R3 + 'value-round4-search-games_ep04096', None, ('7 种蒸馏目标', '7 distillation targets'), 'dead', ['be295041061167a97e7b5923460dfa2c52dabd156bba2d3810bfb9e5b4f56f1e']),
    _d('round-4', R3 + 'value-round4-search-games_ep04096', R3 + 'policy-round4-sim200_ep04096-puct-lr3e-4', ('第 4 轮', 'Round 4'), 'works', ['12-12 第 4 轮 · PUCT / Gumbel 教师']),
    _d('value-5', R3 + 'policy-round4-sim200_ep04096-puct-lr3e-4', None, ('中盘起点的价值头', 'A value head from middle games'), 'dead', ['baf85dac554d7cc721c05c5c41611dcf0ad1681e54653542071b13020f0bc055']),
    _d('capacity', R3 + 'value-round4-search-games_ep04096', 'capacity res15x128-pool', ('更大的网络', 'Larger networks'), 'works', ['12-13 · 网络容量']),
    _d('recipe', 'capacity res15x128-pool', None, ('训练方案', 'Training recipes'), 'dead', ['12-13 · 训练方案']),
    _d('n1', 'capacity res15x128-pool', 'w3a', ('数据集 N1', 'Dataset N1'), 'works', ['12-13 · 加入数据集 N1']),
    _d('n2', 'w3a', 'w4a', ('数据集 N2', 'Dataset N2'), 'works', ['12-13 · 加入数据集 N2']),
    _d('n3', 'w4a', 'w6a', ('数据集 N3', 'Dataset N3'), 'works', ['12-13 · 加入数据集 N3']),
    _d('n4', 'w6a', 'w8big', ('数据集 N4', 'Dataset N4'), 'works', ['12-13 · 加入数据集 N4']),
]
