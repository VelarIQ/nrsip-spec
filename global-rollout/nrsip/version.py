"""NRSIP compatibility matrix and version helpers.

Phase 0 scope:
- define role-based accepted envelope versions
- keep enforcement opt-in so existing wire behavior is preserved
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re


SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def _parse_semver(value: str) -> tuple[int, int, int]:
    match = SEMVER_RE.fullmatch(value.strip())
    if not match:
        raise ValueError(f"Invalid semver value: {value!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


@dataclass(frozen=True)
class VersionRange:
    """Inclusive min/max semver range."""

    min_inclusive: str
    max_inclusive: str

    def contains(self, version: str) -> bool:
        target = _parse_semver(version)
        return _parse_semver(self.min_inclusive) <= target <= _parse_semver(self.max_inclusive)


@dataclass
class CompatibilityMatrix:
    """Accepted NRSIP envelope version ranges per peer role."""

    role_ranges: dict[str, list[VersionRange]] = field(
        default_factory=lambda: {
            "mobile_client": [VersionRange("1.0.0", "1.0.999")],
            "validator": [VersionRange("1.0.0", "1.0.999")],
            "coordinator": [VersionRange("1.0.0", "1.0.999")],
            "gateway": [VersionRange("1.0.0", "1.0.999")],
        }
    )

    def is_supported(self, role: str, version: str) -> bool:
        ranges = self.role_ranges.get(role, [])
        if not ranges:
            return False
        return any(vr.contains(version) for vr in ranges)

    def assert_supported(self, role: str, version: str) -> None:
        if not self.is_supported(role, version):
            raise ValueError(
                f"NRSIP version {version!r} is not supported for role {role!r}"
            )
