"""Privacy gate: decide per project and per role whether a call may leave the machine.

Default is local. A cloud call needs the project to be ``cloud_allowed`` AND that specific role
opted in with a model. The gate only returns a decision plus an auditable permit; it does not
send anything itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

Sensitivity = Literal["local_only", "cloud_allowed"]


@dataclass(frozen=True)
class Policy:
    sensitivity: Sensitivity = "local_only"
    cloud_models: dict[str, str | None] = field(default_factory=dict)  # role -> cloud model

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Policy":
        """Parse untrusted config; anything unexpected falls back to local-only."""
        if not isinstance(data, dict):
            return cls()
        sensitivity = data.get("sensitivity")
        if sensitivity not in ("local_only", "cloud_allowed"):
            sensitivity = "local_only"
        cloud = data.get("cloud")
        models = {str(k): v for k, v in cloud.items() if isinstance(v, str) and v} if isinstance(cloud, dict) else {}
        return cls(sensitivity=sensitivity, cloud_models=models)


@dataclass(frozen=True)
class CloudCallPermit:
    project: str
    role: str
    model: str
    chunk_ids: list[str] = field(default_factory=list)
    authorized_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class Decision:
    target: Literal["local", "cloud"]
    model: str | None = None
    permit: CloudCallPermit | None = None


def route_call(policy: Policy, project: str, role: str, chunk_ids: list[str] | None = None) -> Decision:
    model = policy.cloud_models.get(role)
    if policy.sensitivity != "cloud_allowed" or not model:
        return Decision(target="local")
    permit = CloudCallPermit(project=project, role=role, model=model, chunk_ids=[str(c) for c in (chunk_ids or [])])
    return Decision(target="cloud", model=model, permit=permit)
