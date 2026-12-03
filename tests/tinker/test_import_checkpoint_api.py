"""API endpoints a multi-adapter trainer adds: checkpoint import and PEFT adapter download."""

import asyncio
import hashlib
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from skyrl.tinker import api, types
from skyrl.tinker.db_models import CheckpointDB, CheckpointStatus, ModelDB, SessionDB

BASE_MODEL = "org/base-27b"


@pytest.fixture()
def trainer(tmp_path):
    """(call, checkpoints_base): run an endpoint coroutine against a fresh trainer database."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tinker.db'}")
    checkpoints = tmp_path / "checkpoints"
    config = SimpleNamespace(base_model=BASE_MODEL, checkpoints_base=checkpoints, backend_config={})
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(engine_config=config)))

    async def setup():
        async with engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)

    asyncio.run(setup())

    def call(endpoint, *args):
        async def run():
            async with AsyncSession(engine) as session:
                return await endpoint(*args, request, session)

        return asyncio.run(run())

    def query(fn):
        async def run():
            async with AsyncSession(engine) as session:
                return await fn(session)

        return asyncio.run(run())

    yield SimpleNamespace(call=call, query=query, checkpoints=checkpoints, request=request)
    asyncio.run(engine.dispose())


def import_request(**overrides):
    fields = dict(model_id="model_seed2", checkpoint_id="000012", base_model=BASE_MODEL, lora_rank=32, lora_seed=2)
    fields.update(overrides)
    return api.ImportCheckpointRequest(**fields)


def test_import_registers_a_foreign_state_that_load_weights_accepts(trainer, tmp_path):
    archive = tmp_path / "seed2-000012.tar.gz"
    archive.write_bytes(b"state-of-seed-2")

    reply = trainer.call(api.import_checkpoint, import_request(archive_uri=str(archive)))
    assert reply.path == "tinker://model_seed2/weights/000012" and reply.created
    placed = trainer.checkpoints / "model_seed2" / "000012.tar.gz"
    assert placed.read_bytes() == b"state-of-seed-2" and reply.archive == str(placed)

    # The checks create_training_client_from_state_with_optimizer goes through.
    info = trainer.call(api.get_weights_info, api.WeightsInfoRequest(tinker_path=reply.path))
    assert (info.base_model, info.is_lora, info.lora_rank) == (BASE_MODEL, True, 32)

    async def rows(session):
        return (
            await session.get(ModelDB, "model_seed2"),
            await session.get(SessionDB, api.IMPORTED_SESSION_ID),
            await session.get(CheckpointDB, ("model_seed2", "000012", types.CheckpointType.TRAINING)),
        )

    model, session_row, checkpoint = trainer.query(rows)
    # Neither the stale-session cleanup (active sessions) nor an unload touches the source model.
    assert model.status == "unloaded" and session_row.status == "imported"
    assert checkpoint.status == CheckpointStatus.COMPLETED


def test_import_is_idempotent_and_holds_several_seeds(trainer, tmp_path):
    for seed in (1, 2, 3):
        archive = tmp_path / f"s{seed}.tar.gz"
        archive.write_bytes(f"seed{seed}".encode())
        request = import_request(model_id=f"model_seed{seed}", lora_seed=seed, archive_uri=str(archive))
        assert trainer.call(api.import_checkpoint, request).created
        # A repeat without the archive finds the placed file.
        again = trainer.call(api.import_checkpoint, import_request(model_id=f"model_seed{seed}", lora_seed=seed))
        assert not again.created
    for seed in (1, 2, 3):
        assert (trainer.checkpoints / f"model_seed{seed}" / "000012.tar.gz").read_bytes() == f"seed{seed}".encode()


@pytest.mark.parametrize(
    "overrides, status",
    [
        (dict(base_model="org/other-model"), 400),
        (dict(), 404),  # no archive anywhere
        (dict(archive_uri="/nonexistent/000012.tar.gz"), 404),
        (dict(archive_uri="gs://bucket/run/checkpoints/model_seed2/000012.tar.gz"), 400),  # no mirror configured
    ],
)
def test_import_refusals(trainer, overrides, status):
    with pytest.raises(HTTPException) as raised:
        trainer.call(api.import_checkpoint, import_request(**overrides))
    assert raised.value.status_code == status

    async def model(session):
        return await session.get(ModelDB, "model_seed2")

    assert trainer.query(model) is None


def test_import_refuses_a_rank_that_contradicts_the_registered_model(trainer, tmp_path):
    archive = tmp_path / "a.tar.gz"
    archive.write_bytes(b"x")
    trainer.call(api.import_checkpoint, import_request(archive_uri=str(archive)))
    with pytest.raises(HTTPException) as raised:
        trainer.call(
            api.import_checkpoint, import_request(checkpoint_id="000013", lora_rank=16, archive_uri=str(archive))
        )
    assert raised.value.status_code == 409


def test_import_with_a_mirror_copies_to_the_mirror_for_every_trainer_rank(trainer, monkeypatch):
    trainer.request.app.state.engine_config.backend_config = {"checkpoint_mirror_gcs": "gs://bucket/run/checkpoints/"}
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="123\n", stderr="")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    source = "gs://bucket/seed-run/checkpoints/model_seed2/000012.tar.gz"
    reply = trainer.call(api.import_checkpoint, import_request(archive_uri=source))
    mirror = "gs://bucket/run/checkpoints/model_seed2/000012.tar.gz"
    assert reply.archive == mirror
    assert commands == [["gcloud", "storage", "cp", source, mirror]]
    assert not (trainer.checkpoints / "model_seed2").exists()

    # Already in the mirror: nothing is copied, the object is only looked up.
    commands.clear()
    reply = trainer.call(api.import_checkpoint, import_request(checkpoint_id="000013"))
    assert reply.archive == mirror.replace("000012", "000013")
    assert [c[:4] for c in commands] == [["gcloud", "storage", "objects", "describe"]]


def test_peft_download_serves_the_exported_adapter(trainer, tmp_path):
    archive = tmp_path / "a.tar.gz"
    archive.write_bytes(b"x")
    trainer.call(api.import_checkpoint, import_request(archive_uri=str(archive)))

    async def add_sampler_checkpoint(session):
        session.add(
            CheckpointDB(
                model_id="model_seed2",
                checkpoint_id="000013",
                checkpoint_type=types.CheckpointType.SAMPLER,
                status=CheckpointStatus.COMPLETED,
            )
        )
        await session.commit()

    trainer.query(add_sampler_checkpoint)

    def download(checkpoint_id):
        async def run(session):
            return await api.download_peft_adapter(trainer.request, "model_seed2", checkpoint_id, session)

        return trainer.query(run)

    with pytest.raises(HTTPException) as raised:
        download("000013")  # saved in push mode: no export beside the checkpoint
    assert raised.value.status_code == 404

    sampler_dir = trainer.checkpoints / "model_seed2" / "sampler_weights"
    sampler_dir.mkdir(parents=True)
    (sampler_dir / "000013.peft.tar").write_bytes(b"peft-tar-bytes")
    response = download("000013")
    assert response.headers["x-adapter-sha256"] == hashlib.sha256(b"peft-tar-bytes").hexdigest()
    assert response.headers["content-length"] == str(len(b"peft-tar-bytes"))

    with pytest.raises(HTTPException) as raised:
        download("000099")
    assert raised.value.status_code == 404
