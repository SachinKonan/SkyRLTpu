"""2026-12-11 guards: the Kakeya runners graded nothing for 2.4 h because every kkfarm refused their grader hash."""
import json

import pytest

from tpu.momo import cli
from tpu.science import grading_transport as gt


def registry(tmp_path, farms):
    path = tmp_path / 'farms.json'
    path.write_text(json.dumps({'farms': [dict(name=n, internal_url=f'http://{n}:24800') for n in farms]}))
    return path


def env(path):
    return {'SKYRL_OPEN_GRADING': '1', 'SKYRL_GRADING_REGISTRY': str(path)}


def answers(by_farm):
    def get(url):
        host = url.split('//')[1].split(':')[0]
        a = by_farm[host]
        if isinstance(a, Exception):
            raise a
        return a
    return get


def test_preflight_fails_when_no_farm_accepts_the_client_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(gt, 'local_grader_sha256', lambda: '7c111ef5' + '0' * 56)
    path = registry(tmp_path, ['a', 'b'])
    farm = {'ready': True, 'families': {'kakeya': {}}, 'grader_sha256': '0e0f9900' + '0' * 56}
    with pytest.raises(cli.SpecError, match='0 of 2 kakeya farms'):
        cli.grading_preflight('kakeya', env(path), get=answers({'a': farm, 'b': farm}))


def test_preflight_passes_with_one_matching_farm_and_ignores_other_families(tmp_path, monkeypatch):
    client = '0e0f9900' + '0' * 56
    monkeypatch.setattr(gt, 'local_grader_sha256', lambda: client)
    path = registry(tmp_path, ['a', 'b', 'c'])
    out = cli.grading_preflight('kakeya', env(path), get=answers({
        'a': {'ready': True, 'families': {'kakeya': {}}, 'grader_sha256': client},
        'b': {'ready': True, 'families': {'routing': {}}, 'grader_sha256': 'x' * 64},
        'c': OSError('down')}))
    assert out['matched'] == 1 and out['farms'] == 2


def test_preflight_skipped_without_open_grading(tmp_path):
    assert cli.grading_preflight('kakeya', {}) == {}


def test_missing_grader_hash_is_a_hard_error(monkeypatch):
    monkeypatch.setenv('SKYRL_GRADER_HASH_FILES', 'no_such_module.py')
    with pytest.raises(gt.GraderHashError):
        gt.local_grader_sha256()
