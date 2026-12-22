"""Package only this implementation and generate a pinned SkyPilot task."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import yaml

from .config import ACCELERATOR_RUNTIME, Config


GRADING_BUNDLE_FILES = ("__init__.py", "math_grade.py", "math_runner.py", "farm_resources.py", "cgroup_limits.py",
                        "cpu_slots.py", "worker.py", "grading_dedup.py", "grading_transport.py",
                        "routing_resources.py", "placement_resources.py", "placement_runtime.py", "rewards.py", "core_pool.py",
                        "unit.py",
                        # New-env families (agent/newenvs): grading_transport/worker dispatch to them.
                        "isolation.py", "kakeya_grade.py", "kakeya_runner.py", "kakeya_verify.py",
                        "ahc.py", "ahc_ray.py", "ahc_resources.py", "ahc_run.c", "manifests/ahc-v1.json",
                        "cpu_class.py")


def janestreet_files(repo, package="janestreet"):
    folder = Path(repo) / "tpu/science" / package
    return sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                  and p.suffix in (".py", ".sh"))


def runtime_start(config, source):
    """Pinned extraction and bootstrap shared by managed and direct hosts."""
    worker_root = 'export SCIENCE_WORKER_ROOT="$code"\n' if config.grading_families else ''
    return f'''set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
# Snap's dispatcher moves gcloud into a login-session scope, which may die
# after SSH disconnects. Invoke the SDK script inside the workload cgroup.
if [ -x /snap/google-cloud-cli/current/bin/gcloud ]; then
  export PATH="/snap/google-cloud-cli/current/bin:$PATH"
fi
code="$HOME/.cache/skyrl-ray-code/$RAY_TRAIN_CODE_SHA256"
if [ ! -f "$code/.complete" ]; then
  mkdir -p "$code"
  gcloud storage cp "$RAY_TRAIN_CODE" "$code/code.tar.gz"
  printf '%s  %s\\n' "$RAY_TRAIN_CODE_SHA256" "$code/code.tar.gz" | sha256sum -c -
  tar -xzf "$code/code.tar.gz" -C "$code"
  touch "$code/.complete"
fi
export PYTHONPATH="$code:$code/tpu${{PYTHONPATH:+:$PYTHONPATH}}"
{worker_root}exec python3 -m tpu.swarm.ray_train.bootstrap "$code/{source}"
'''


def build(profile, output, *, _executor_only=False, direct=False):
    """direct: an assigned-host profile, deployed by assigned_launch over SSH (its task YAML is unused)."""
    config = Config.load(profile)
    if config.assigned_host_ips and not direct and not _executor_only:
        raise ValueError("assigned-host profiles must use direct deployment; never provision or attach them through SkyPilot")
    if (config.science_task or config.grading_science_task) and not _executor_only:
        # A science launch also needs its grader code, inputs, environment and
        # host preparation. Never return an executable generic-only science job.
        # Assigned hosts (direct) use the same archive; assigned_launch adds the same science_preparation
        # to its launch scripts and ignores the task YAML, and tpu/science itself stays unchanged.
        from tpu.science.package_training import package
        task = package(profile, output)
        doc = yaml.safe_load(task.read_text())
        return Path(output).resolve() / 'science-training.tar.gz', doc['envs']['RAY_TRAIN_CODE'], task
    package = Path(__file__).resolve().parent
    repo = package.parents[2]
    # Native client parity is checked by source_ready after extracting the
    # checksum-verified base and applying overlays. The checkout's Discover
    # file is not necessarily the client deployed from that base bundle.
    for name in config.runtime_baselines.values():
        baseline = json.loads((package / "runtime_baselines" / name).read_text())
        if baseline.get("schema") != 1 or not baseline.get("packages"):
            raise ValueError("runtime baseline must contain a captured schema-1 package inventory")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "ray-training.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for path in sorted(package.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and (
                path.suffix in (".py", ".json", ".md", ".patch")
                or path.parent == package / "client_env" and path.name in ("pyproject.toml", "uv.lock")
            ):
                bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
        for name in ("select_v4_32_topology.py", "select_v4_64_topology.py", "select_v6e_32_topology.py",
                     "select_v5p_32_topology.py"):
            selector = repo / "tpu/swarm" / name
            bundle.add(selector, arcname=str(selector.relative_to(repo)))
        # MOMO block runner (python -m tpu.momo.cli on a generation host next to local_notrain --driver ingress).
        # Pure Python, imported by nothing else in the bundle.
        for path in sorted((repo / "tpu/momo").glob("*.py")):
            bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
        if config.grading_families:
            # Ray graders on farms and trainer hosts import these by reference
            # from $code; farms have no science preamble for AC2-only grading.
            for name in GRADING_BUNDLE_FILES:
                path = repo / "tpu/science" / name
                if path.is_file():
                    bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
            if "janestreet" in config.grading_families:
                # The TPU family's Ray task, per-chip supervisor, settings and vendored evaluator. A subpackage, so
                # grader_sha256 (top-level tpu/science/*.py) and every other family's hash stay as they were.
                for path in janestreet_files(repo):
                    bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
            if "craftax" in config.grading_families:
                # The Craftax family package (harness, speed patches, child, Ray task, settings, seed program and
                # its baseline). Its own subpackage, so grader_sha256 and the other families' hashes do not move.
                for path in janestreet_files(repo, "craftax"):
                    bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
                for name in ("baseline.json",):
                    bundle.add(repo / "tpu/science/craftax" / name, arcname=f"tpu/science/craftax/{name}", recursive=False)
            if "zapbench" in config.grading_families:
                # The ZAPBench family package (harness, child, Ray task, data prep, settings, seed program and its
                # baseline). Its own subpackage, so grader_sha256 and the other families' hashes do not move.
                for path in janestreet_files(repo, "zapbench"):
                    bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
                for name in ("baseline.json", "prompt.md"):
                    bundle.add(repo / "tpu/science/zapbench" / name, arcname=f"tpu/science/zapbench/{name}", recursive=False)
        if config.placement_ranks:
            # Bootstrap/configuration must know chip resources before the
            # placement payload prepares candidate and grader dependencies.
            for name in ("__init__.py", "placement_slots.py"):
                path = repo / "tpu/science" / name
                bundle.add(path, arcname=str(path.relative_to(repo)))
        if config.requires_source_overlay:
            # Training overlays remain independent of the sampling-only judge.
            from .overlay import manifest
            records = manifest(repo, config)
            prefix = "tpu/swarm/ray_train/source_overlay/"
            for name in records:
                bundle.add(repo / name, arcname=prefix + name, recursive=False)
            data = json.dumps(records, sort_keys=True).encode()
            info = tarfile.TarInfo(prefix + "manifest.json")
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
        if config.frozen_benchmark or config.bootstrap_layers:
            for path in sorted((repo / "tpu/swarm/bench").glob("*.py")):
                bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
        if config.arena_samples or config.arena_grader_rank is not None:
            for path in sorted((repo / "tpu/pallas_arena").rglob("*.py")):
                if "__pycache__" not in path.parts:
                    bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
    with archive.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    uri = config.bucket.rstrip("/") + "/code-bundles/ray-training-" + digest + ".tar.gz"
    source = "tpu/swarm/ray_train/profiles/" + Path(profile).name
    if Path(profile).resolve().parent != package / "profiles":
        raise ValueError("profile must be in this package's profiles directory")
    is_v4 = config.accelerator.startswith("tpu-v4-")
    zone = config.effective_zone
    # Graders resolve their job directories and runner module from $code.
    worker_root = 'export SCIENCE_WORKER_ROOT="$code"\n' if config.grading_families else ''
    runtime = ACCELERATOR_RUNTIME[config.accelerator]
    # Each archive is immutable and has no shared-tree credentials or unrelated
    # agent edits. Existing training code comes from the SHA-pinned base bundle.
    task = dict(name=config.run_id, resources=dict(cloud="gcp", zone=zone,
        accelerators=config.accelerator,
        accelerator_args=dict(gcp_queued_resource=not config.od_v4_64_subset, runtime_version=runtime),
        use_spot=not config.od_v4_64_subset, disk_size=300 if is_v4 else 150,
        job_recovery=dict(strategy="FAILOVER", max_restarts_on_errors=config.max_restarts_on_errors)),
        envs=dict(RAY_TRAIN_CODE=uri, RAY_TRAIN_CODE_SHA256=digest),
        run=runtime_start(config, source))
    path = output / (config.run_id + ".yaml")
    path.write_text(yaml.safe_dump(task, sort_keys=False))
    return archive, uri, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    parser.add_argument("--output", required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    archive, uri, task = build(args.profile, args.output)
    if args.upload:
        subprocess.run(["gcloud", "storage", "cp", "--no-clobber", str(archive), uri], check=True)
    print(f"archive={archive}\nuri={uri}\ntask={task}")


if __name__ == "__main__":
    main()
