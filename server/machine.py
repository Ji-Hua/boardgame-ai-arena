"""How busy the training machine is, from the monitoring (Prometheus) that watches it anyway."""
from __future__ import annotations

import json
import os
from urllib.parse import urlencode
import urllib.request

from .shapes import Machine

PROMETHEUS = os.environ.get('LAB_PROMETHEUS', 'http://192.168.68.102:9090')
HOST = '192.168.68.88'
QUERIES = dict(
    gpu=f'avg(DCGM_FI_DEV_GPU_UTIL{{instance=~"{HOST}:.*"}})',
    gpu_memory=f'100 * sum(DCGM_FI_DEV_FB_USED{{instance=~"{HOST}:.*"}}) / sum(DCGM_FI_DEV_FB_USED{{instance=~"{HOST}:.*"}} + DCGM_FI_DEV_FB_FREE{{instance=~"{HOST}:.*"}})',
    cpu=f'100 * (1 - avg(rate(node_cpu_seconds_total{{instance=~"{HOST}:.*",mode="idle"}}[2m])))',
    memory=f'100 * (1 - sum(node_memory_MemAvailable_bytes{{instance=~"{HOST}:.*"}}) / sum(node_memory_MemTotal_bytes{{instance=~"{HOST}:.*"}}))')


def _ask(query):
    try:
        with urllib.request.urlopen(f'{PROMETHEUS}/api/v1/query?{urlencode(dict(query=query))}', timeout=3) as answer:
            return float(json.load(answer)['data']['result'][0]['value'][1])
    except (OSError, ValueError, KeyError, IndexError):
        return None


def load():
    return Machine(**{name: _ask(query) for name, query in QUERIES.items()})
