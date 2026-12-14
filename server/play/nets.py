"""Every network of the models table, built from its file alone.

Four families, told apart by the names of their weights: fully connected (`net.*`), the small convolutional networks of the
training platform (`conv.*`, `head.*`), residual towers (`stem.*`, `blocks.*`) and the copy of 518e with another value head
(`vhead.*` beside `conv.*`). The sizes are the sizes of the weights; only the kind of block and the activation must be told.
Submodules keep the names the files use.
"""
from __future__ import annotations

from collections import OrderedDict
import re

import torch
from torch import nn

PATH = 6  # path lengths and walls of both sides, the extra input of many value heads


class Network(nn.Module):
    """policy(scores for the 209 moves) and, where there is one, a value in -1..1 for the player to move."""
    planes = 0          # 7 or 11 input planes; 0: the flat input of 292 numbers
    path = False        # the value head also reads the path features
    valued = False

    def forward(self, x, path=None):
        raise NotImplementedError


def _activation(leaky):
    return nn.LeakyReLU(0.01) if leaky else nn.ReLU()


def _dense(sizes):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class Dense(Network):
    def __init__(self, sizes):
        super().__init__()
        self.net = _dense(sizes)

    def forward(self, x, path=None):
        return self.net(x), None, None


class ResidualPair(nn.Module):
    def __init__(self, a, b, leaky):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), _activation(leaky), nn.Conv2d(b, b, 3, padding=1))
        self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1)
        self.activation = _activation(leaky)

    def forward(self, x):
        return self.activation(self.convs(x) + self.skip(x))


class PathValue(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.mlp, self.skip = _dense([inputs, width, 1]), nn.Linear(PATH, 1)

    def forward(self, x):
        return self.mlp(x) + self.skip(x[:, -PATH:])


class Convolutional(Network):
    def __init__(self, planes, channels, width, variant='baseline', leaky=False, two_stage=False, value=None):
        """value: None, or dict(source='hidden' | 'conv' | 'none', width=None or a number, path=whether it reads the path features)"""
        super().__init__()
        self.planes, self.valued, self.path, layers, a = planes, value is not None, bool(value and value['path']), [], planes
        for b in channels:
            if variant == 'resnet':
                layers.append(ResidualPair(a, b, leaky))
            else:
                layers += [nn.Conv2d(a, b, 3, padding=1), _activation(leaky)]
                if variant == 'deep':
                    layers += [nn.Conv2d(b, b, 3, padding=1), _activation(leaky)]
            a = b
        self.conv, flat = nn.Sequential(*layers), a * 81
        self.head = nn.Sequential(nn.Linear(flat, width), _activation(leaky), nn.Linear(width, 209))
        self.action_type_head = nn.Linear(width, 2) if two_stage else None
        self.value_head = None
        if value:
            self.source = value['source']
            inputs = {'hidden': width, 'conv': flat, 'none': 0}[self.source]
            self.value_head = PathValue(inputs + PATH, value['width']) if self.path else _dense([inputs, value['width'], 1]) if value['width'] else nn.Linear(inputs, 1)

    def forward(self, x, path=None):
        conv = self.conv(x).flatten(1)
        hidden = self.head[1](self.head[0](conv))
        value = None
        if self.value_head is not None:
            inputs = {'hidden': hidden, 'conv': conv, 'none': conv[:, :0]}[self.source]
            value = self.value_head(torch.cat((inputs, path), 1) if self.path else inputs)[:, 0].tanh()
        return self.head[2](hidden), value, None if self.action_type_head is None else self.action_type_head(hidden)


class Pool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(2 * width, width)

    def forward(self, x):
        return x + self.fc(torch.cat((x.mean((2, 3)), x.amax((2, 3))), 1))[:, :, None, None]


class Block(nn.Module):
    def __init__(self, width, pool):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width)
        self.c2, self.b2 = nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width)
        self.pool = Pool(width) if pool else None

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(x + self.b2(self.c2(y if self.pool is None else self.pool(y))))


class Tower(Network):
    def __init__(self, planes, width, pools, valued):
        """pools: for every block, whether it adds the global mean and maximum."""
        super().__init__()
        self.planes, self.valued, self.path = planes, valued, valued
        self.stem = nn.Sequential(nn.Conv2d(planes, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(width, p) for p in pools])
        self.head = nn.Sequential(nn.Conv2d(width, 32, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 81, 256), nn.ReLU(), nn.Linear(256, 209))
        if valued:
            self.vconv = nn.Sequential(nn.Conv2d(width, 32, 1), nn.ReLU(), nn.Flatten())
            self.vhead = _dense([32 * 81 + 2 * width + PATH, 128, 1])

    def forward(self, x, path=None):
        h = self.blocks(self.stem(x))
        value = self.vhead(torch.cat((self.vconv(h), h.mean((2, 3)), h.amax((2, 3)), path), 1))[:, 0].tanh() if self.valued else None
        return self.head(h), value, None


class Small(Network):
    planes, path, valued = 11, True, True

    def __init__(self):
        super().__init__()
        a = nn.LeakyReLU
        self.conv = nn.Sequential(nn.Conv2d(11, 32, 3, padding=1), a(), nn.Conv2d(32, 64, 3, padding=1), a(), nn.Conv2d(64, 64, 3, padding=1), a(), nn.Flatten())
        self.fc, self.out, self.vhead = nn.Sequential(nn.Linear(5184, 256), a()), nn.Linear(256, 209), _dense([256 + PATH, 128, 1])

    def forward(self, x, path=None):
        h = self.fc(self.conv(x))
        return self.out(h), self.vhead(torch.cat((h, path), 1))[:, 0].tanh(), None


def _renamed(key):
    """The platform's own names for the parts of a residual tower (its variant 'tower') -> those of the side experiments"""
    if found := re.match(r'conv\.trunk\.(\d+)\.(.+)', key):
        n, rest = int(found[1]), found[2]
        return f'stem.{n}.{rest}' if n < 3 else f"blocks.{n - 3}.{rest.replace('conv', 'c').replace('norm', 'b')}"
    for old, new in (('conv.policy.0.', 'head.0.'), ('head.0.', 'head.3.'), ('head.2.', 'head.5.'), ('value_head.conv.', 'vconv.'), ('value_head.mlp.', 'vhead.')):
        if key.startswith(old):
            return new + key[len(old):]
    raise ValueError(f'unknown part {key}')


def build(weights, config):
    """The network with these weights. config: what the old platform wrote beside them, {} for the files of the side experiments."""
    if 'conv.trunk.0.weight' in weights:
        weights = OrderedDict((_renamed(k), v) for k, v in weights.items())
    net = _shape(weights, config)
    net.load_state_dict(weights)
    return net


def _shape(weights, config):
    size = lambda key, axis=0: weights[key].shape[axis]
    if 'net.0.weight' in weights:
        layers = sorted(int(k.split('.')[1]) for k in weights if k.endswith('.weight'))
        return Dense([size('net.0.weight', 1), *(size(f'net.{i}.weight') for i in layers)])
    if 'stem.0.weight' in weights:
        blocks = 1 + max(int(m[1]) for m in (re.match(r'blocks\.(\d+)\.', k) for k in weights) if m)
        return Tower(size('stem.0.weight', 1), size('stem.0.weight'), [f'blocks.{i}.pool.fc.weight' in weights for i in range(blocks)], 'vhead.0.weight' in weights)
    if 'fc.0.weight' in weights:
        return Small()
    first = next(k for k in ('value_head.mlp.0.weight', 'value_head.0.weight', 'value_head.weight', None) if k is None or k in weights)
    value = first and dict(path='.mlp.' in first, width=None if first == 'value_head.weight' else size(first))
    if value:
        value['source'] = {0: 'none', size('head.0.weight'): 'hidden', size('head.0.weight', 1): 'conv'}[size(first, 1) - PATH * value['path']]
    return Convolutional(size('conv.0.weight' if 'conv.0.weight' in weights else 'conv.0.convs.0.weight', 1), config.get('cnn_channels') or [32, 64, 64], size('head.0.weight'),
                         config.get('cnn_variant') or 'baseline', (config.get('cnn_activation') or 'relu') == 'leaky_relu', 'action_type_head.weight' in weights, value)


def load(path):
    """The network in a file, ready to play on the CPU."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    if 'model_state_dict' in data:
        weights, config = data['model_state_dict'], data['model_config']
    elif 'arch' in data:
        weights, config = data['state'], {}
    else:  # the capacity study kept only the weights; its copies of 518e have that network's activation
        weights, config = data, dict(cnn_activation='leaky_relu')
    return build(weights, config).eval().requires_grad_(False)
