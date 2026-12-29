import io
import json
import tarfile
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

from rosai.cells import completion
from rosai.cost import CostCeilingError, guard_sagemaker
from rosai.cuad import CUAD_CATEGORIES, load_categories
from rosai.pack import load_pack
from rosai.prepare import prepare, split_rows
from rosai.sagemaker import LaunchError, bundle, job_request, run
from rosai.sagemaker_job import JobError, run_eval, spaced, unpack_adapter

_CONFIGS = sorted(Path("configs").glob("sagemaker-*.yaml"))
_MINI = Path("tests/fixtures/cuad_mini/pack.yaml")


def _args(config="configs/sagemaker-pilot.yaml", **changes):
    given = {
        "config": config, "pack": "packs/legal.yaml", "role": None, "bucket": None,
        "adapter_job": None, "resume_job": None, "launch": False,
    }
    return Namespace(**(given | changes))


class _Client:
    def __init__(self):
        self.calls = []

    def put_object(self, **kwargs):
        self.calls.append(("put", kwargs))

    def create_training_job(self, **kwargs):
        self.calls.append(("create", kwargs))


@pytest.mark.parametrize("path", _CONFIGS, ids=lambda path: path.stem)
def test_every_config_fits_its_own_price_ceiling(path):
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    usd = guard_sagemaker(
        region=raw["region"],
        instance=raw["instance"],
        seconds=raw["max_runtime_seconds"],
        max_usd=raw["max_usd"],
    )
    assert 0 < usd <= raw["max_usd"]
    assert load_categories(path) == CUAD_CATEGORIES


def test_an_unpriced_machine_or_a_long_job_is_refused():
    with pytest.raises(CostCeilingError):
        guard_sagemaker(region="ap-southeast-2", instance="ml.p5.48xlarge", seconds=60, max_usd=99)
    with pytest.raises(CostCeilingError):
        guard_sagemaker(region="us-east-1", instance="ml.g5.2xlarge", seconds=36000, max_usd=5)


def test_without_launch_nothing_is_sent(capsys):
    client = _Client()
    run(_args(role="arn", bucket="b"), clients=(client, client))
    assert client.calls == []
    assert "nothing was started" in capsys.readouterr().out


def test_launch_uploads_the_code_and_starts_one_capped_job():
    client = _Client()
    name = run(_args(role="arn", bucket="b", launch=True), clients=(client, client))
    (_, upload), (_, job) = client.calls
    assert upload["Key"] == f"rosai/{name}/code/code.tar.gz"
    assert job["StoppingCondition"]["MaxRuntimeInSeconds"] == 5400
    assert job["ResourceConfig"]["InstanceCount"] == 1
    assert job["CheckpointConfig"]["S3Uri"] == f"s3://b/rosai/{name}/checkpoints/"


def test_launch_without_a_role_or_bucket_is_refused():
    with pytest.raises(SystemExit):
        run(_args(launch=True), clients=(_Client(), _Client()))


def test_resume_reads_the_old_checkpoints_and_scoring_reads_the_adapter():
    train = yaml.safe_load(Path("configs/sagemaker-train.yaml").read_text(encoding="utf-8"))
    score = yaml.safe_load(Path("configs/sagemaker-eval-dev.yaml").read_text(encoding="utf-8"))
    common = {"name": "new", "role": "arn", "bucket": "b"}
    resumed = job_request(train, **common, resume_job="old")
    assert resumed["CheckpointConfig"]["S3Uri"] == "s3://b/rosai/old/checkpoints/"
    tuned = job_request(score, **common, adapter_job="old")
    uris = [c["DataSource"]["S3DataSource"]["S3Uri"] for c in tuned["InputDataConfig"]]
    assert uris == ["s3://b/rosai/new/code/", "s3://b/rosai/old/output/"]
    assert "CheckpointConfig" not in tuned
    with pytest.raises(LaunchError):
        job_request(train, **common, adapter_job="old")
    with pytest.raises(LaunchError):
        job_request(score, **common, resume_job="old")


def test_the_bundle_holds_only_the_code_and_this_run():
    payload = bundle("configs/sagemaker-pilot.yaml", "packs/legal.yaml", "train")
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        names = set(archive.getnames())
    outside = {name for name in names if not name.startswith("rosai/")}
    assert outside == {"run.yaml", "pack.yaml", "run.sh", "requirements.txt"}
    assert "rosai/sagemaker_job.py" in names
    assert any(name.endswith(".csv") for name in names)


def test_split_rows_uses_the_same_contracts_as_prepare():
    pack = load_pack(_MINI)
    splits = split_rows(pack, categories=("Governing Law",))
    proof = prepare(pack).split_proof
    assert {row[0] for row in splits["dev"]} == set(proof.dev_ids)
    assert {row[0] for row in splits["train"]} == set(proof.train_ids) - set(proof.dev_ids)


def test_a_sample_of_contracts_is_spread_and_whole():
    rows = [(f"c{n:02}", "test", category) for n in range(20) for category in ("a", "b")]
    picked = spaced(rows, 4)
    assert sorted({row[0] for row in picked}) == ["c00", "c05", "c10", "c15"]
    assert len(picked) == 8
    assert spaced(rows, None) == tuple(rows)


class _Oracle:
    def generate(self, cells):
        return [completion(cell) for cell in cells]


def _eval_config(tmp_path, split):
    path = tmp_path / "run.yaml"
    path.write_text(
        "job: eval\nmodel: {id: m, max_seq_length: 64, max_new_tokens: 8}\n"
        f"split: {split}\ncategories: [Governing Law]\n",
        encoding="utf-8",
    )
    return path


def test_right_answers_score_one_and_are_written_down(tmp_path):
    summary = run_eval(_eval_config(tmp_path, "dev"), _MINI, tmp_path / "out", engine=_Oracle())
    assert summary["scores"]["detection_f1"] == 1.0
    assert summary["tuned"] is False
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["split"] == "dev"


def test_scoring_the_training_contracts_is_refused(tmp_path):
    with pytest.raises(JobError):
        run_eval(_eval_config(tmp_path, "train"), _MINI, tmp_path / "out", engine=_Oracle())


def test_an_adapter_is_unpacked_from_the_train_job_output(tmp_path):
    source = tmp_path / "adapter"
    source.mkdir()
    (source / "adapter_model.safetensors").write_bytes(b"lora")
    channel = tmp_path / "channel" / "output"
    channel.mkdir(parents=True)
    with tarfile.open(channel / "model.tar.gz", "w:gz") as archive:
        archive.add(source, arcname="adapter")
    assert (unpack_adapter(tmp_path / "channel", tmp_path / "x") / "adapter_model.safetensors").is_file()
    with pytest.raises(JobError):
        unpack_adapter(tmp_path / "empty", tmp_path / "y")
