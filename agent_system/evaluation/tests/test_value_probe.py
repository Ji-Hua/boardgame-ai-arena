"""Value suites scored by a network and its PUCT search."""
import torch

from agent_system.evaluation import probes, value_probe
from agent_system.training.dqn.model import CNNQNetwork
from agent_system.training.dqn.observation_cnn import CNN_CHANNELS, CNN_V2_CHANNELS


def network(channels, seed=0):
    torch.manual_seed(seed)
    net = CNNQNetwork(in_channels=channels, cnn_channels=[4], dense_width=16, value_head=True,
                      value_arch={"source": "hidden", "width": 8, "path": True})
    net.eval()
    return net


def test_report_counts_every_labelled_position_at_each_budget():
    suite = probes.build('human-barrier', 'v1')
    for channels in (CNN_CHANNELS, CNN_V2_CHANNELS):
        report = value_probe.evaluate(suite, network(channels), searches=(4, 8))
        summary = report['summary']
        assert report['sha256'] == suite['sha256'] and len(report['items']) == 22
        assert summary['value']['count'] == 20 and 0 <= summary['value']['passed'] <= 20
        assert set(summary['searches']) == {'4', '8'}
        assert all(r['q_count'] == 20 and r['avoid_count'] == 2 for r in summary['searches'].values())
        for item in report['items']:
            assert -1 <= item['network_value'] <= 1
            if 'value' in item:
                assert item['value_ok'] == (item['network_value'] * item['value'] > 0)
        assert 0 <= summary['mirror_agreement'] <= 1


def test_avoid_fails_when_the_search_plays_the_labelled_move():
    suite = probes.build('human-barrier', 'v1')
    row = next(r for r in suite['positions'] if r['id'] == 'ply16')
    report = value_probe.evaluate(dict(suite, positions=[row]), network(CNN_CHANNELS), searches=(1,))
    item = report['items'][0]
    assert item['searches']['1']['avoid_ok'] == (item['searches']['1']['move'] not in row['avoid'])
    forced = dict(row, avoid=[item['searches']['1']['move']])
    report = value_probe.evaluate(dict(suite, positions=[forced]), network(CNN_CHANNELS), searches=(1,))
    assert report['items'][0]['searches']['1']['avoid_ok'] is False
    assert report['summary']['mirror_agreement'] is None
