"""Auth stub. A static bearer token maps to a user and a role in config/users.json.

This is a placeholder for a demo. A real deployment would validate an OAuth or
SSO token (OIDC) and read the role from the identity provider's group claims.
The rest of the service only depends on the User object returned here.
"""
from __future__ import annotations

import hmac
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class User:
    user: str
    role: str


class AuthError(Exception):
    pass


def load_users(path: str | Path) -> dict[str, User]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {token: User(entry["user"], entry["role"]) for token, entry in raw["tokens"].items()}


def authenticate(authorization: str | None, users: dict[str, User]) -> User:
    if not authorization:
        raise AuthError("missing Authorization header")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthError("expected 'Authorization: Bearer <token>'")
    token = token.strip()
    for known, user in users.items():
        if hmac.compare_digest(known.encode(), token.encode()):
            return user
    raise AuthError("unknown token")
