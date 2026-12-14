"""The roadmap: which lines of work were tried, what each step set out to change, and what came of it. Every node states its
conclusion in one sentence and names the evidence for it; the evidence is drawn from the records, never typed in here.

A node: id, parent, Chinese and English title, verdict ('dead': it did not work; 'works'; 'stub': not opened yet),
Chinese and English conclusion, evidence and the models that stand for it.

Evidence:
  ('runs', title, title_en, [run, ...] | MLP)  the win rate against Random at the end of each training
  ('curves', title, title_en, [run, ...])      the win rate against Random while they trained
  ('ladder', title, title_en, [model, ...])    the win rates against the fixed opponents of the ladder
  ('elo', title, title_en, [model, ...])       the rating on the ladder
A model: (name, the model it is compared with, or None).
"""

MLP = 'all-mlp'  # every MLP training of at least 1,000 games

NODES = [
    dict(id='mlp', parent=None, title=('MLP + DQN', 'MLP + DQN'), verdict='dead',
         conclusion=('赢不了随机走子：24 次训练，结束时对随机策略胜率最高 11%。', 'It cannot beat random moves: in 24 trainings the best win rate against Random at the end was 11%.'),
         evidence=[('runs', '各次 MLP 训练结束时对随机策略的胜率', 'Win rate against Random at the end of each MLP training', MLP)],
         models=[('mlp_stable', None)]),
    dict(id='mlp-wider', parent='mlp', title=('加大 MLP', 'A larger MLP'), verdict='dead',
         conclusion=('参数量增加到 3 倍，胜率没有提高：5%、0%、0%。', 'Three times the parameters did not raise the win rate: 5%, 0%, 0%.'),
         evidence=[('runs', '不同大小的 MLP 训练 1,000 局后对随机策略的胜率', 'Win rate against Random after 1,000 games, by size of the MLP',
                    ['dqn_mlp256x2_1k_001', 'dqn_mlp512x2_1k_001', 'dqn_mlp512x512x256_1k_001'])],
         models=[]),
    dict(id='cnn', parent='mlp', title=('改用 CNN', 'Switch to a CNN'), verdict='works',
         conclusion=('训练方法不变，对随机策略胜率从 6% 升到 65%。', 'With the same training, the win rate against Random rose from 6% to 65%.'),
         evidence=[('runs', '相同训练下 MLP 与 CNN 对随机策略的胜率', 'Win rate against Random, MLP and CNN trained the same way',
                    ['dqn_double_dqn_distance_delta_w004_2k_001', 'dqn_cnn_distance_delta_w004_random_2k_001']),
                   ('curves', '训练过程中对随机策略的胜率', 'Win rate against Random during training',
                    ['dqn_double_dqn_distance_delta_w004_2k_001', 'dqn_cnn_distance_delta_w004_random_2k_001']),
                   ('elo', '统一天梯 Elo', 'Elo on the unified ladder', ['mlp_stable', 'cnn_random_2k'])],
         models=[('cnn_random_2k', 'mlp_stable')]),
    dict(id='cnn-more', parent='cnn', title=('之后的路线', 'What came next'), verdict='stub',
         conclusion=('尚未整理。', 'Not written up yet.'), evidence=[], models=[]),
]
