"""Retention-class routing (GEN-016; design GEN-014 sections 3 and 5).

Three classes, ordered: zero < delinked < contribute. A caller of one class can
call every model whose `min_class` is at or below that class. A request never
goes to a model of a higher class, and the gateway never falls back to another
model.

Effective class of a caller:
  - capability token: the optional claim `rc` (absent or unknown = "zero");
  - service token:    SERVICE_TOKEN_CLASSES, by caller name (default "zero").

Route of a model (the provider setting that keeps the model's class):
  - bedrock (Converse): Converse cannot select a Mantle project, so the
    account mode decides. BEDROCK_ACCOUNT_MODE "none" (default, fail closed)
    gives a route only to a model with min_class "zero"; "default" also to
    "delinked". "contribute" has no Converse route.
  - bedrock_mantle: min_class "zero" sends no project. A higher min_class
    sends `OpenAI-Project: <id>` from MANTLE_PROJECTS_JSON[min_class][region].
    The project comes from the MODEL's class, never the caller's, so a request
    never runs in a looser mode than the model needs. Missing = no route.
  - vertex, runner, openai_compat: no per-class switch on our side.

RETENTION_CLASS_ENFORCE false (default): nothing is refused and /v1/models is
not filtered (dev and the internal clients keep working). The Mantle project header is
still sent when MANTLE_PROJECTS_JSON names one; with the default `{}` nothing
changes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .capability import RETENTION_CLASSES, retention_class

if TYPE_CHECKING:
    from .catalog import CatalogEntry
    from .config import Settings

logger = logging.getLogger(__name__)

CLASSES = RETENTION_CLASSES
_RANK = {c: i for i, c in enumerate(CLASSES)}
DEFAULT_CLASS = "zero"

# Bedrock account data-retention mode -> the highest model class it serves.
_ACCOUNT_MODE_CLASS = {"none": "zero", "default": "delinked"}

# /v1/models `locked_reason` values (include_locked=true).
LOCKED_CLASS = "class"
LOCKED_CLASS_UNKNOWN = "class_unknown"
LOCKED_ROUTE = "route_unconfigured"


def rank(cls: str) -> int:
    return _RANK[cls]


def normalize(value) -> str:
    """A class name, or "zero" for anything that is not one (fail closed)."""
    return value if isinstance(value, str) and value in _RANK else DEFAULT_CLASS


def claim_class(claims: dict | None) -> str:
    """Effective class of a capability token: the optional `rc` claim.
    Absent, not a string, or an unknown value = "zero"."""
    return retention_class(claims)


def parse_service_classes(raw: str) -> dict[str, str]:
    """SERVICE_TOKEN_CLASSES "name:class,name:class" -> {name: class}.

    Keyed by the caller NAME of OASIS_GENERATION_SERVICE_TOKENS (name:token), so
    the class setting never holds a token. An entry with an unknown class is
    dropped (that caller stays "zero")."""
    out: dict[str, str] = {}
    for item in (raw or "").split(","):
        name, sep, cls = item.strip().partition(":")
        name, cls = name.strip(), cls.strip()
        if not sep or not name:
            continue
        if cls not in _RANK:
            logger.warning("SERVICE_TOKEN_CLASSES: unknown class %r for %r; caller stays zero", cls, name)
            continue
        out[name] = cls
    return out


def service_class(settings: "Settings", client: str | None) -> str:
    """Effective class of a service-token caller. Default "zero"."""
    return parse_service_classes(settings.service_token_classes).get(client or "", DEFAULT_CLASS)


def parse_mantle_projects(raw: str) -> dict[str, dict[str, str]]:
    """MANTLE_PROJECTS_JSON -> {class: {region: project_id}}.

    Malformed JSON or a wrong shape = {} (no project, so a model above "zero"
    on Mantle has no route: fail closed). Entries for "zero" are ignored: a
    zero-class model never sends a project."""
    try:
        doc = json.loads(raw or "{}")
    except ValueError:
        logger.error("MANTLE_PROJECTS_JSON is not valid JSON; no Mantle project is configured")
        return {}
    if not isinstance(doc, dict):
        logger.error("MANTLE_PROJECTS_JSON must be a JSON object; no Mantle project is configured")
        return {}
    out: dict[str, dict[str, str]] = {}
    for cls, regions in doc.items():
        if cls not in _RANK or cls == DEFAULT_CLASS or not isinstance(regions, dict):
            continue
        ids = {r: p for r, p in regions.items() if isinstance(r, str) and isinstance(p, str) and p}
        if ids:
            out[cls] = ids
    return out


@dataclass(frozen=True)
class Route:
    ok: bool
    project: str | None = None   # Mantle OpenAI-Project id; None = send none


def route(entry: "CatalogEntry", settings: "Settings", region: str | None = None) -> Route:
    """The provider route that keeps `entry` in its own class. Not ok = no route.

    An unclassified entry (min_class None) is treated as "zero" here; the
    class_unknown refusal is separate (check())."""
    need = entry.min_class or DEFAULT_CLASS
    region = region or settings.bedrock_region
    if entry.backend == "bedrock":
        account = _ACCOUNT_MODE_CLASS.get(settings.bedrock_account_mode, DEFAULT_CLASS)
        return Route(rank(need) <= rank(account))
    if entry.backend == "bedrock_mantle":
        if need == DEFAULT_CLASS:
            return Route(True)
        project = parse_mantle_projects(settings.mantle_projects_json).get(need, {}).get(region)
        return Route(bool(project), project)
    return Route(True)


def mantle_project(entry: "CatalogEntry", settings: "Settings", region: str | None = None) -> str | None:
    """The OpenAI-Project id for a Mantle call of `entry`, or None."""
    if entry.backend != "bedrock_mantle":
        return None
    return route(entry, settings, region).project


def lock_reason(entry: "CatalogEntry", effective: str, settings: "Settings",
                region: str | None = None, *, check_route: bool = True) -> str | None:
    """Why `effective` may not call `entry` (a LOCKED_* value), or None if it may.
    Order: class_unknown, class, route_unconfigured. `check_route` False skips
    the route (a call forwarded whole to another gateway, which routes it)."""
    if entry.min_class is None:
        return LOCKED_CLASS_UNKNOWN
    if rank(entry.min_class) > rank(effective):
        return LOCKED_CLASS
    if check_route and not route(entry, settings, region).ok:
        return LOCKED_ROUTE
    return None


@dataclass(frozen=True)
class Refusal:
    status: int
    code: str
    message: str
    extra: dict


def check(entry: "CatalogEntry", effective: str, settings: "Settings",
          region: str | None = None, *, check_route: bool = True) -> Refusal | None:
    """The refusal for a call of `entry` by a caller of class `effective`, or
    None when the call may go ahead. Always None when enforcement is off."""
    if not settings.retention_class_enforce:
        return None
    reason = lock_reason(entry, effective, settings, region, check_route=check_route)
    if reason is None:
        return None
    if reason == LOCKED_CLASS_UNKNOWN:
        return Refusal(403, "class_unknown",
                       f"{entry.public_id} has no retention class yet; it cannot be called",
                       {"model": entry.public_id, "class": effective})
    if reason == LOCKED_CLASS:
        return Refusal(403, "class_not_allowed",
                       f"{entry.public_id} needs retention class {entry.min_class}; "
                       f"this account has class {effective}",
                       {"model": entry.public_id, "required_class": entry.min_class, "class": effective})
    return Refusal(503, "class_route_unconfigured",
                   f"{entry.public_id} has no provider route for retention class {entry.min_class} "
                   "on this gateway",
                   {"model": entry.public_id, "required_class": entry.min_class})


def unknown_model_refusal(model: str, effective: str) -> Refusal:
    """class_unknown for a model id with no catalog entry (a routed or forwarded
    call): no class is known, so the call is refused (fail closed)."""
    return Refusal(403, "class_unknown", f"{model!r} has no retention class on this gateway",
                   {"model": model, "class": effective})
