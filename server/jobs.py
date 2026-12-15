"""Starting and stopping runs. Until the new system runs them itself (step 5 of docs/rebuild/README.md), the old Job
controller does: this module asks it, and adds nothing of its own. The controller checks every submission and
decides; its refusals are passed on in its own words.

A change needs the platform token. The visitor gives it with the request and it is handed on, never stored here.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from urllib.parse import quote

from .shapes import JobDraft, JobEntry, JobOptions, JobRange

API = os.environ.get('LAB_JOBS_API', 'http://192.168.68.102:8790/api/v1/jobs')
CALIBRATION = 'calib-v1'
# The controller's bounds and what it takes when nothing is said (apps/jobs/controller.py: LIMITS, DEFAULTS).
RANGES = dict(cpus=(1, 12), memory_gb=(2, 48), timeout_h=(0.05, 72))
DEFAULTS = {True: dict(cpus=6, memory_gb=24, timeout_h=12), False: dict(cpus=4, memory_gb=8, timeout_h=6)}


class Refused(Exception):
    """The controller said no, or could not be reached."""

    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


class Jobs:
    def __init__(self, api=API, timeout=20):
        self.api, self.timeout = api.rstrip('/'), timeout

    def ask(self, path='', body=None, token=None, post=False, text=False):
        request = urllib.request.Request(self.api + path, method='POST' if post else 'GET',
                                         data=None if body is None else json.dumps(body).encode())
        if body is not None:
            request.add_header('Content-Type', 'application/json')
        if token:
            request.add_header('X-Platform-Token', token)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as answer:
                raw = answer.read().decode()
                return raw if text else json.loads(raw)
        except urllib.error.HTTPError as error:
            try:
                detail = json.loads(error.read().decode()).get('detail')
            except (ValueError, AttributeError):
                detail = None
            raise Refused(error.code, detail if isinstance(detail, str) else json.dumps(detail) if detail else error.reason) from None
        except (OSError, ValueError) as error:
            raise Refused(503, f'the Job controller did not answer: {type(error).__name__}') from None

    def options(self):
        system, entries = self.ask('/system'), self.ask('/entrypoints')
        gpu = (system.get('gpu') or {}).get('gpus') or []
        return JobOptions(
            writes=bool(system.get('writes_enabled')), source=entries.get('source_commit'), gpu=gpu[0]['name'] if gpu else None,
            cpu_runs=system.get('max_cpu_jobs'), ranges={k: JobRange(low=low, high=high) for k, (low, high) in RANGES.items()},
            entries=[JobEntry(id=name, title=meta.get('title') or name, about=meta.get('description'), kind=meta.get('kind', ''), gpu=bool(meta.get('gpu')),
                              format=meta.get('format', 'json'), templates=meta.get('templates') or [], follow_ups=meta.get('kind') == 'train',
                              **DEFAULTS[bool(meta.get('gpu'))]) for name, meta in entries['entrypoints'].items()])

    def entry(self, name):
        entries = self.ask('/entrypoints')['entrypoints']
        if name not in entries:
            raise LookupError(name)
        return entries[name]

    def blank(self, name, template=None):
        """A new run of one kind: the controller's example, or one of the configuration files kept with the code."""
        meta = self.entry(name)
        if template:
            config = self.ask(f'/templates/{quote(name)}/{quote(template)}', text=True)
        else:
            config = json.dumps(meta.get('template') or {}, indent=2, ensure_ascii=False) if meta.get('format') != 'yaml' else ''
        return JobDraft(entry=name, name='', experiment=None, config=config, format=meta.get('format', 'json'), on_success=[], priority=0,
                        **DEFAULTS[bool(meta.get('gpu'))])

    def copy(self, id):
        """What an earlier run was started with, to start it again with a change."""
        job = self.ask(f'/{quote(id)}')
        spec, meta = job['spec'], self.entry(job['entrypoint'])
        config, form = spec['config'], meta.get('format', 'json')
        if form != 'yaml':
            config = json.dumps(json.loads(config) if isinstance(config, str) else config, indent=2, ensure_ascii=False)
        resources = {**DEFAULTS[bool(meta.get('gpu'))], **{k: v for k, v in (spec.get('resources') or {}).items() if k in RANGES}}
        return JobDraft(entry=job['entrypoint'], name=job['name'], experiment=job.get('experiment'), config=config, format=form,
                        on_success=list(spec.get('on_success') or []), priority=job.get('priority') or 0, **resources)

    def rating(self, sha, name):
        """A model on the unified ladder: the calibration protocol, played directly."""
        draft = self.blank('run_arena_matrix')
        name = re.sub(r'[^A-Za-z0-9._-]+', '-', name).strip('-.') or sha[:12]  # the controller's rule for names
        config = dict(json.loads(draft.config), candidates=[sha], names={sha: f'{name}-argmax'}, gate=CALIBRATION, workers=8)
        return draft.model_copy(update=dict(name=f'{name}-calib'[:80], config=json.dumps(config, indent=2, ensure_ascii=False), cpus=8, memory_gb=16, timeout_h=12))

    def start(self, draft, token):
        body = dict(entrypoint=draft.entry, config=draft.config, name=draft.name or None, experiment=draft.experiment or None, priority=draft.priority,
                    resources=dict(cpus=draft.cpus, memory_gb=draft.memory_gb, timeout_h=draft.timeout_h))
        if draft.on_success:
            body['on_success'] = draft.on_success
        job = self.ask(body=body, token=token, post=True)
        return job['id']

    def cancel(self, id, token):
        self.ask(f'/{quote(id)}/cancel', token=token, post=True)

    def log(self, id, lines=200):
        return self.ask(f'/{quote(id)}/log?tail={int(lines)}', text=True)
