"""Price a SageMaker training job, and start it only when told to."""

import io
import json
import re
import tarfile
import time
from pathlib import Path

import yaml

from rosai.cost import guard_sagemaker

# AWS's own account for its Deep Learning Containers in both priced regions.
_IMAGE = (
    "763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:"
    "2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker-v1.12"
)
_HERE = Path(__file__).resolve().parent
_UNPACK = (
    "mkdir -p /opt/ml/code && tar -xzf /opt/ml/input/data/code/code.tar.gz "
    "-C /opt/ml/code && exec bash /opt/ml/code/run.sh"
)


class LaunchError(Exception):
    """The job cannot be started as asked."""


def bundle(config: str | Path, pack: str | Path, job: str) -> bytes:
    """rosai plus this run's files. Nothing else in the folder is uploaded."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(_HERE.iterdir()):
            if path.suffix in (".py", ".csv"):
                archive.add(path, arcname=f"rosai/{path.name}")
        archive.add(config, arcname="run.yaml")
        archive.add(pack, arcname="pack.yaml")
        archive.add(_HERE / "container" / "run.sh", arcname="run.sh")
        archive.add(_HERE / "container" / f"{job}.txt", arcname="requirements.txt")
    return buffer.getvalue()


def job_request(
    raw: dict,
    *,
    name: str,
    role: str,
    bucket: str,
    adapter_job: str | None = None,
    resume_job: str | None = None,
) -> dict:
    """The CreateTrainingJob request. SageMaker calls a scoring pass a training job too."""
    if raw["job"] == "train" and adapter_job:
        raise LaunchError("--adapter-job is for a scoring config")
    if raw["job"] != "train" and resume_job:
        raise LaunchError("--resume-job is for a train config")
    root = f"s3://{bucket}/rosai"
    channels = [_channel("code", f"{root}/{name}/code/")]
    if adapter_job:
        channels.append(_channel("adapter", f"{root}/{adapter_job}/output/"))
    request = {
        "TrainingJobName": name,
        "RoleArn": role,
        "AlgorithmSpecification": {
            "TrainingImage": _IMAGE.format(region=raw["region"]),
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["bash", "-c", _UNPACK],
        },
        "InputDataConfig": channels,
        # SageMaker adds /<job name>/output/model.tar.gz to this.
        "OutputDataConfig": {"S3OutputPath": root},
        "ResourceConfig": {
            "InstanceType": raw["instance"],
            "InstanceCount": 1,
            "VolumeSizeInGB": 100,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": int(raw["max_runtime_seconds"])},
        "Tags": [{"Key": "project", "Value": "rosai"}],
    }
    if raw["job"] == "train":
        request["CheckpointConfig"] = {
            "S3Uri": f"{root}/{resume_job or name}/checkpoints/",
            "LocalPath": "/opt/ml/checkpoints",
        }
    return request


def _channel(name: str, uri: str) -> dict:
    return {
        "ChannelName": name,
        "DataSource": {
            "S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": uri,
                "S3DataDistributionType": "FullyReplicated",
            }
        },
    }


def job_name(config: str | Path) -> str:
    stem = re.sub(r"[^a-z0-9-]+", "-", Path(config).stem.lower().removeprefix("sagemaker-"))
    return f"rosai-{stem}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"


def run(args, clients=None) -> str:
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    usd = guard_sagemaker(
        region=raw["region"],
        instance=raw["instance"],
        seconds=int(raw["max_runtime_seconds"]),
        max_usd=float(raw["max_usd"]),
    )
    name = job_name(args.config)
    request = job_request(
        raw,
        name=name,
        role=args.role or "ROLE_ARN",
        bucket=args.bucket or "BUCKET",
        adapter_job=args.adapter_job,
        resume_job=args.resume_job,
    )
    if raw["job"] != "train":
        print("scoring", f"the adapter from {args.adapter_job}" if args.adapter_job
              else "the untouched model")
    print(f"at most ${usd:.2f} on {raw['instance']} in {raw['region']}")
    if not args.launch:
        print(json.dumps(request, indent=2))
        print("dry run: nothing was started. Add --launch to start it.")
        return name
    if not args.role or not args.bucket:
        raise SystemExit("--launch needs --role and --bucket")
    s3, sagemaker = clients or _clients(raw["region"])
    s3.put_object(
        Bucket=args.bucket,
        Key=f"rosai/{name}/code/code.tar.gz",
        Body=bundle(args.config, args.pack, raw["job"]),
    )
    sagemaker.create_training_job(**request)
    print(f"started {name}")
    return name


def _clients(region: str):
    try:
        import boto3
    except ImportError as exc:
        raise SystemExit('--launch needs boto3: pip install -e ".[aws]"') from exc
    return boto3.client("s3", region_name=region), boto3.client("sagemaker", region_name=region)
