"""The roadmap's structure: the models are its nodes, the directions of experiment its branches. Only the structure and
a sentence or two for each direction are written here; everything shown about a model or a direction is drawn from the
records by the same template for all of them.

A stage: Chinese and English name, a band of the map from left to right.
A model: its name and the stage it belongs to.
A direction: id, the model it starts from (None: from nothing), the model it led to (None: it led nowhere), Chinese and
English title, verdict ('works': it led to a better model; 'dead': it did not; 'open': not settled or not written up),
the trainings it consists of (their names, or ALL_MLP) and Chinese and English summary.
"""

ALL_MLP = 'all-mlp'  # every MLP training of at least 1,000 games

STAGES = [('DQN 强化学习', 'DQN reinforcement learning')]

MODELS = [
    dict(name='mlp_stable', stage=0),
    dict(name='cnn_random_2k', stage=0),
]

DIRECTIONS = [
    dict(id='dqn-mlp', source=None, target='mlp_stable', title=('MLP + DQN', 'MLP + DQN'), verdict='works', runs=ALL_MLP,
         summary=('24 次训练，结束时对随机策略胜率最高 11%。', 'In 24 trainings the best win rate against Random at the end was 11%.')),
    dict(id='mlp-wider', source='mlp_stable', target=None, title=('加大 MLP', 'A larger MLP'), verdict='dead',
         runs=['dqn_mlp256x2_1k_001', 'dqn_mlp512x2_1k_001', 'dqn_mlp512x512x256_1k_001'],
         summary=('参数量增加到 3 倍，对随机策略胜率没有提高。', 'Three times the parameters did not raise the win rate against Random.')),
    dict(id='cnn', source='mlp_stable', target='cnn_random_2k', title=('改用 CNN', 'Switch to a CNN'), verdict='works',
         runs=['dqn_double_dqn_distance_delta_w004_2k_001', 'dqn_cnn_distance_delta_w004_random_2k_001'],
         summary=('训练方法相同，对随机策略胜率从 6% 升到 65%。', 'Trained the same way, the win rate against Random rose from 6% to 65%.')),
    dict(id='cnn-next', source='cnn_random_2k', target=None, title=('之后的方向', 'What came next'), verdict='open', runs=[],
         summary=('尚未整理。', 'Not written up yet.')),
]
