"""What a network looks like, layer by layer, worked out from the few numbers that are kept with a model.

The parameters of the layers must add up to the recorded total; if they do not, the description is wrong and is not given.
"""
from __future__ import annotations

import json
import re

ACTIONS, SQUARES, PATH = 209, 81, 6  # a move is one of 209 numbers; PATH: path lengths and walls of both sides


def dense(inputs, outputs):
    return inputs * outputs + outputs


def conv(inputs, outputs, size=3, bias=True):
    return size * size * inputs * outputs + (outputs if bias else 0)


def _value(c, hidden, flat):
    """The old value heads -> (layer text, parameters)."""
    arch = c.get('cnn_value_arch')
    if not arch:
        return f'{hidden}→1', dense(hidden, 1)
    inputs = {'hidden': hidden, 'conv': flat, 'none': 0}[arch['source']] + (PATH if arch.get('path') else 0)
    extra = dense(PATH, 1) if arch.get('path') else 0
    return f"{inputs}→{arch['width']}→1" + (f' + {PATH}→1' if extra else ''), dense(inputs, arch['width']) + dense(arch['width'], 1) + extra


def _mlp(c):
    sizes = [c.get('obs_size') or 292, *(c.get('hidden_layers') or [c['hidden_size']] * 2)]
    return dict(family='mlp', key=f"mlp {'-'.join(map(str, sizes))}", title=f"MLP {'×'.join(map(str, sizes[1:]))}", planes=None, inputs=sizes[0], blocks=0, width=max(sizes[1:]),
                layers=[('dense', f'{a}→{b}', dense(a, b)) for a, b in zip(sizes, sizes[1:])] + [('moves', f'{sizes[-1]}→{ACTIONS}', dense(sizes[-1], ACTIONS))])


def _cnn(c):
    if c.get('cnn_variant') == 'tower':  # the residual network, written by the training platform itself
        return _residual(len(c['cnn_channels']), c['cnn_channels'][0], 3, bool(c.get('cnn_value_head')), c['in_channels'])
    planes, channels, width, variant = c.get('in_channels') or 7, c.get('cnn_channels') or [32, 64, 64], c.get('dense_width') or 256, c.get('cnn_variant') or 'baseline'
    layers, inputs = [], planes
    for out in channels:
        if variant == 'baseline':
            layers.append(('conv', f'3×3, {inputs}→{out}', conv(inputs, out)))
        else:
            skip = conv(inputs, out, 1) if variant == 'resnet' and inputs != out else 0
            layers.append(('block' if variant == 'resnet' else 'conv2', f'2 × 3×3, {inputs}→{out}', conv(inputs, out) + conv(out, out) + skip))
        inputs = out
    flat = inputs * SQUARES
    layers += [('dense', f'{flat}→{width}', dense(flat, width)), ('moves', f'{width}→{ACTIONS}', dense(width, ACTIONS))]
    key = f"cnn {variant} {planes}:{'-'.join(map(str, channels))}:{width}"
    if c.get('cnn_hierarchical'):
        layers.append(('kind', f'{width}→2', dense(width, 2)))
        key += ' two-stage'
    if c.get('cnn_value_head'):
        text, parameters = _value(c, width, flat)
        layers.append(('value', text, parameters))
        key += f' value {text}'
    kind = {'baseline': 'CNN', 'deep': 'CNN (deeper)', 'resnet': 'Residual CNN'}[variant]
    return dict(family='cnn', key=key, title=f"{kind} {'-'.join(map(str, channels))}", planes=planes, inputs=None, blocks=len(channels), width=max(channels), layers=layers)


def _residual(blocks, width, pool, value, planes=11):
    pools = blocks // pool if pool else 0
    layers = [('conv', f'3×3, {planes}→{width}', conv(planes, width, bias=False) + 2 * width),
              ('blocks', f'{blocks} × (2 × 3×3, {width}→{width})', blocks * 2 * (conv(width, width, bias=False) + 2 * width))]
    if pools:
        layers.append(('pool', f'{pools} × ({2 * width}→{width})', pools * dense(2 * width, width)))
    policy = 32 * SQUARES
    layers += [('squeeze', f'1×1, {width}→32', conv(width, 32, 1)), ('dense', f'{policy}→256', dense(policy, 256)), ('moves', f'256→{ACTIONS}', dense(256, ACTIONS))]
    if value:
        inputs = policy + 2 * width + PATH
        layers.append(('value', f'1×1, {width}→32; {inputs}→128→1', conv(width, 32, 1) + dense(inputs, 128) + dense(128, 1)))
    return dict(family='residual', key=f"residual {planes}:{blocks}x{width}{f' pool {pool}' if pool else ''}{' value' if value else ''}", title=f"ResNet {blocks}×{width}",
                planes=planes, inputs=None, blocks=blocks, width=width, layers=layers)


def _small():
    """The network of 518e as the big-network experiment rebuilt it: the same policy, a larger value head."""
    d = _cnn(dict(in_channels=11))
    d['layers'].append(('value', f'{256 + PATH}→128→1', dense(256 + PATH, 128) + dense(128, 1)))
    return d | dict(key=d['key'] + ' value 262→128→1')


def count(description):
    return sum(parameters for *_, parameters in description['layers'])


def describe(model):
    """model: a row of the table models -> the description, or None if it is unknown or does not add up."""
    details, name, total = json.loads(model['details'] or '{}'), model['architecture'] or '', model['parameters']
    c = {k.removeprefix('model_config.'): v for k, v in details.items() if k.startswith('model_config.')}
    found = re.match(r'res(\d+)x(\d+)$', name)
    if c.get('model_arch') == 'mlp':
        out = _mlp(c)
    elif c.get('model_arch') == 'cnn':
        out = _cnn(c)
    elif name == 'small':
        out = _small()
    elif found:
        blocks, width = int(found[1]), int(found[2])
        options = [_residual(blocks, width, pool, value) for value in (True, False) for pool in (3, 2, 0)]
        out = next((d for d in options if count(d) == total), None)
    else:  # the capacity study's two copies of the network of 518e; the recorded total tells whether there is a value head
        rebuilt = _cnn(dict(in_channels=11)) if name.startswith('teacher') else None
        out = rebuilt if rebuilt and count(rebuilt) == total else rebuilt and _cnn(dict(in_channels=11, cnn_value_head=True, cnn_value_arch=dict(source='hidden', width=32, path=True)))
    if out is None or total and count(out) != total:
        return None
    return out | dict(parameters=count(out))
