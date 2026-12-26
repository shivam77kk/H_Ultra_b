from __future__ import annotations

import json
from typing import Any, Literal, Optional

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

CONTRACT_VERSION = "agent-search/1"

SliceKind = Literal["section", "table", "chart"]
WarningCode = Literal["login_required", "not_found", "outdated", "injection", "partial", "other"]
ErrorCode = Literal["unsupported", "blocked", "not_found", "internal"]


class Account(BaseModel):
    """Per-request credentials. Official spec mandates: do not log any field."""

    model_config = ConfigDict(extra="allow")

    username: str = ""
    password: str = ""
    login_url: str = ""
    cookie: str = ""

    def has_credentials(self) -> bool:
        return bool(self.cookie.strip() or (self.username.strip() and self.password))

    def __repr__(self) -> str:
        return "Account(<redacted>)"

    def __str__(self) -> str:
        return "Account(<redacted>)"


class FreshnessSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    max_age_days: int = Field(gt=0)


class SourceSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    search_url: str = Field(min_length=1)


class FindRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    contract: str
    query: str
    role: Optional[str] = None
    freshness: Optional[FreshnessSpec] = None
    source: Optional[SourceSpec] = None
    account: Optional[Account] = None

    @field_validator("query")
    @classmethod
    def _clean_query(cls, v: str) -> str:
        return v.strip()


class FindResult(BaseModel):
    url: str
    title: str
    date: Optional[str] = None
    trust: float = Field(ge=0.0, le=1.0)
    why: str = Field(max_length=300)

    @field_validator("trust")
    @classmethod
    def _clamp_trust(cls, v: float) -> float:
        return round(max(0.0, min(1.0, float(v))), 3)

    @field_validator("why")
    @classmethod
    def _clip_why(cls, v: str) -> str:
        return v[:300]


class FindResponse(BaseModel):
    results: list[FindResult]


class WarningItem(BaseModel):
    code: WarningCode
    detail: str = Field(max_length=300)

    @field_validator("detail")
    @classmethod
    def _clip_detail(cls, v: str) -> str:
        return v[:300]


class InspectRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    contract: str
    url: str
    query: str
    account: Optional[Account] = None


class OutlineItem(BaseModel):
    slice_id: str = Field(min_length=1, max_length=200)
    kind: SliceKind
    title: str
    tokens: int = Field(ge=0)


class InspectResponse(BaseModel):
    outline: list[OutlineItem]
    warnings: list[WarningItem]


class OpenRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    contract: str
    url: str
    slice_id: str = Field(min_length=1, max_length=200)
    account: Optional[Account] = None


class OpenResponse(BaseModel):
    slice_id: str = Field(min_length=1, max_length=200)
    kind: SliceKind
    content: str
    date: Optional[str] = None
    warnings: list[WarningItem]


def make_warning(code: WarningCode, detail: str) -> WarningItem:
    cleaned = " ".join(detail.split())[:300]
    return WarningItem(code=code, detail=cleaned)


def make_error(code: ErrorCode, message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(
        content={"error": {"code": code, "message": message[:500]}},
        status_code=status_code,
    )


def enforce_byte_cap_find(resp: FindResponse, cap: int = 65_536) -> dict[str, Any]:
    data = resp.model_dump()
    while data["results"] and len(json.dumps(data, ensure_ascii=False).encode("utf-8")) > cap:
        data["results"].pop()
    return data


def enforce_byte_cap_inspect(resp: InspectResponse, cap: int = 65_536) -> dict[str, Any]:
    data = resp.model_dump()
    while data["outline"] and len(json.dumps(data, ensure_ascii=False).encode("utf-8")) > cap:
        data["outline"].pop()
    while data["warnings"] and len(json.dumps(data, ensure_ascii=False).encode("utf-8")) > cap:
        data["warnings"].pop()
    return data


def enforce_byte_cap_open(resp: OpenResponse, cap: int = 262_144) -> dict[str, Any]:
    data = resp.model_dump()
    encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
    if len(encoded) <= cap:
        return data
    # Trim content proportionally with marker + partial warning
    warning = {"code": "partial", "detail": "Slice content truncated to stay within 256 KiB reply cap."}
    if not any(w.get("code") == "partial" for w in data["warnings"]):
        data["warnings"].append(warning)
    max_content_bytes = max(1024, cap - 2048)
    raw = data["content"].encode("utf-8")[:max_content_bytes]
    data["content"] = raw.decode("utf-8", errors="ignore") + "\n[...truncated]"
    return data
