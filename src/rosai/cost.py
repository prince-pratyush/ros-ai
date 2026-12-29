"""Estimate a Modal run from the published base rates and refuse a ceiling breach."""

from decimal import Decimal

# List prices from https://modal.com/pricing on 19 Oct 2026.
# GPU functions are preemptible. nonpreemptible is unsupported for them
# and triples CPU and memory only on CPU functions, so this table stays at list price.
_GPU_USD_PER_SECOND = {
    "A100-80GB": Decimal("0.000694"),
    "H100": Decimal("0.001097"),
}
_CPU_USD_PER_CORE_SECOND = Decimal("0.0000131")
_MEMORY_USD_PER_GIB_SECOND = Decimal("0.00000222")

# SageMaker training list prices per hour from the AWS price list, December 2026.
_SAGEMAKER_USD_PER_HOUR = {
    ("ap-southeast-2", "ml.g6.xlarge"): Decimal("1.465"),
    ("ap-southeast-2", "ml.g6.2xlarge"): Decimal("1.589"),
    ("ap-southeast-2", "ml.g5.xlarge"): Decimal("1.635"),
    ("ap-southeast-2", "ml.g5.2xlarge"): Decimal("1.9698"),
    ("us-east-1", "ml.g6.xlarge"): Decimal("1.127"),
    ("us-east-1", "ml.g6.2xlarge"): Decimal("1.222"),
    ("us-east-1", "ml.g5.xlarge"): Decimal("1.408"),
    ("us-east-1", "ml.g5.2xlarge"): Decimal("1.515"),
}


class CostCeilingError(Exception):
    """A launch would exceed max_usd or max_gpu_hours."""


def estimate_cost(*, gpu: str, seconds: int, cpu_cores: int, memory_gib: int) -> float:
    duration = Decimal(seconds)
    gpu_usd = duration * _GPU_USD_PER_SECOND[gpu]
    cpu_usd = Decimal(cpu_cores) * duration * _CPU_USD_PER_CORE_SECOND
    memory_usd = Decimal(memory_gib) * duration * _MEMORY_USD_PER_GIB_SECOND
    return float(gpu_usd + cpu_usd + memory_usd)


def guard(
    *,
    gpu: str,
    seconds: int,
    cpu_cores: int,
    memory_gib: int,
    max_usd: float,
    max_gpu_hours: float,
    retries: int = 0,
) -> float:
    attempts = retries + 1
    priced_seconds = seconds * attempts
    usd = estimate_cost(
        gpu=gpu,
        seconds=priced_seconds,
        cpu_cores=cpu_cores,
        memory_gib=memory_gib,
    )
    gpu_hours = priced_seconds / 3600
    print(
        f"estimate ${usd:.6f} on preemptible {gpu} "
        f"for {seconds}s x {attempts} attempts, {cpu_cores} cores, {memory_gib} GiB"
    )
    reasons: list[str] = []
    if usd > max_usd:
        reasons.append(f"${usd:.6f} exceeds ${max_usd:.2f}")
    if gpu_hours > max_gpu_hours:
        reasons.append(f"{gpu_hours:g} gpu hours exceeds {max_gpu_hours:g}")
    if reasons:
        raise CostCeilingError(f"{gpu}: " + "; ".join(reasons))
    return usd


def guard_sagemaker(*, region: str, instance: str, seconds: int, max_usd: float) -> float:
    """The most one job can cost: AWS stops it at `seconds`, so this is a ceiling."""
    rate = _SAGEMAKER_USD_PER_HOUR.get((region, instance))
    if rate is None:
        raise CostCeilingError(f"no price on file for {instance} in {region}")
    usd = float(rate * Decimal(seconds) / 3600)
    if usd > max_usd:
        raise CostCeilingError(f"{instance}: ${usd:.2f} exceeds ${max_usd:.2f}")
    return usd
