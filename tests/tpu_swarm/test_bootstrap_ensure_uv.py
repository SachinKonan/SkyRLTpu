"""ensure_uv: keeps an existing uv, installs a sha256-checked uv from the archive when missing, refuses a bad archive."""
import hashlib, io, os, stat, subprocess, tarfile
import pytest
from tpu.swarm.ray_train import bootstrap


def _archive(tmp_path, payload=b"#!/bin/sh\necho uv 0.13.12\n"):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("uv", "uvx"):
            info = tarfile.TarInfo(name); info.size = len(payload); info.mode = 0o755
            tar.addfile(info, io.BytesIO(payload))
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def _fake_run(data):
    def run(cmd, **kw):
        if cmd[0] == "gcloud":
            open(cmd[-1], "wb").write(data)
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(cmd, 1)
    return run


def test_existing_uv_is_kept(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"; bindir.mkdir(); uv = bindir / "uv"; uv.write_text("#!/bin/sh\n"); uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    called = []
    assert bootstrap.ensure_uv(home=tmp_path / "home", run=lambda *a, **k: called.append(a)) == str(uv)
    assert not called


def test_missing_uv_is_installed_from_archive(tmp_path, monkeypatch):
    data, sha = _archive(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(bootstrap, "UV_ARCHIVE_SHA256", sha)
    home = tmp_path / "home"
    path = bootstrap.ensure_uv(home=home, run=_fake_run(data))
    assert path == str(home / ".local/bin/uv")
    assert os.stat(path).st_mode & stat.S_IXUSR and (home / ".local/bin/uvx").exists()
    assert str(home / ".local/bin") in os.environ["PATH"].split(os.pathsep)


def test_bad_archive_is_refused(tmp_path, monkeypatch):
    data, _ = _archive(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(bootstrap, "UV_ARCHIVE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="sha256"):
        bootstrap.ensure_uv(home=tmp_path / "home", run=_fake_run(data))
    assert not (tmp_path / "home/.local/bin/uv").exists()
