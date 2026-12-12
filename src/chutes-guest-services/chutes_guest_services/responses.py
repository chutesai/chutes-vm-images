from typing import Optional

from pydantic import BaseModel, Field


class AttestationResponse(BaseModel):

    tdx_quote: Optional[str] = Field(
        None, description="Base64 Intel TDX quote (tee_type='tdx')."
    )

    snp_report: Optional[str] = Field(
        None, description="Base64 AMD SEV-SNP report (tee_type='sev-snp')."
    )

    tee_type: str = Field(
        "tdx", description="TEE provider: 'tdx' (default) or 'sev-snp'."
    )

    nvtrust_evidence: str = Field(..., description="")


class CpuBenchmarkResult(BaseModel):
    """Synthetic CPU benchmark result (see ``chutes_guest_services.benchmark.run_cpu_benchmark``).

    ``composite_score`` is the weighted geometric mean of the four sub-scores.
    """

    schema_version: int = Field(1, description="Result schema version.")
    cpu_cores: int = Field(..., description="Logical CPU cores visible in the guest.")
    ram_gb: int = Field(..., description="Total guest RAM in GiB.")
    int_score: float = Field(
        ..., description="Integer throughput (millions of iterations/s)."
    )
    float_score: float = Field(
        ..., description="Floating-point throughput (millions of iterations/s)."
    )
    memory_bandwidth_mb_s: float = Field(
        ..., description="STREAM-like memory copy bandwidth (MB/s)."
    )
    hash_score: float = Field(..., description="sha256 hashing throughput (MB/s).")
    composite_score: float = Field(
        ..., description="Weighted geometric-mean aggregate used downstream."
    )
    duration_ms: int = Field(..., description="Total benchmark wall-clock time (ms).")


class CpuAttestationResponse(BaseModel):
    """Attestation response for a CPU-only (no-GPU) TEE server.

    The runtime evidence is an Intel TDX quote (``tdx_quote``, tee_type='tdx') or an AMD SEV-SNP
    report (``snp_report``, tee_type='sev-snp'). ``nvtrust_evidence`` is always null (no GPU);
    ``benchmark`` carries the CPU benchmark result.
    """

    tdx_quote: Optional[str] = Field(
        None, description="Base64 Intel TDX quote (tee_type='tdx')."
    )
    snp_report: Optional[str] = Field(
        None, description="Base64 AMD SEV-SNP report (tee_type='sev-snp')."
    )
    snp_cert_chain: Optional[str] = Field(
        None,
        description="Base64 SEV-SNP VCEK->ASK->ARK chain (GHCB cert table) when provided inline "
        "(GCP); null on bare-metal where the validator fetches the VCEK from AMD KDS.",
    )
    vtpm_quote: Optional[dict] = Field(
        None,
        description="GCE vTPM measured-boot quote {ak_cert, quote_msg, quote_sig, pcrs} for GCP SNP "
        "image identity; null on bare-metal SNP / TDX.",
    )
    tee_type: str = Field(
        "tdx", description="TEE provider: 'tdx' (default) or 'sev-snp'."
    )
    nvtrust_evidence: Optional[str] = Field(
        default=None,
        description="Always null for CPU-only servers (no GPU evidence).",
    )
    benchmark: CpuBenchmarkResult = Field(..., description="CPU benchmark result.")
