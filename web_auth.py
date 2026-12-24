"""Supabase Auth configuration and access-token verification."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

import jwt


class AuthConfigurationError(RuntimeError):
    pass


class AuthenticationError(ValueError):
    pass


class AuthServiceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class AuthConfig:
    supabase_url: str
    anon_key: str
    app_base_url: str | None
    jwt_secret: str | None

    @property
    def issuer(self) -> str:
        return f"{self.supabase_url}/auth/v1"

    @property
    def jwks_url(self) -> str:
        return f"{self.issuer}/.well-known/jwks.json"


def _origin(value: str, name: str, production: bool) -> str:
    parsed = urlsplit(value)
    local_hosts = {"localhost", "127.0.0.1", "::1"}
    if (
        parsed.scheme not in {"https", "http"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or (production and parsed.scheme != "https")
        or (parsed.scheme == "http" and parsed.hostname not in local_hosts)
    ):
        raise AuthConfigurationError(f"{name} must be an HTTPS origin (HTTP is allowed only for localhost in development).")
    return f"{parsed.scheme}://{parsed.netloc}"


def load_auth_config(environ: dict[str, str] | None = None) -> AuthConfig | None:
    env = os.environ if environ is None else environ
    app_env = env.get("APP_ENV", "development").strip().lower()
    if app_env not in {"development", "production"}:
        raise AuthConfigurationError("APP_ENV must be development or production.")
    production = app_env == "production"
    supabase_url = env.get("SUPABASE_URL", "").strip()
    anon_key = env.get("SUPABASE_ANON_KEY", "").strip()
    jwt_secret = env.get("SUPABASE_JWT_SECRET", "").strip() or None
    app_base_url = env.get("APP_BASE_URL", "").strip()
    configured = any((supabase_url, anon_key, jwt_secret, app_base_url))

    if not configured:
        if production:
            raise AuthConfigurationError("Production requires Supabase Auth configuration.")
        return None
    if not supabase_url or not anon_key:
        raise AuthConfigurationError("Set both SUPABASE_URL and SUPABASE_ANON_KEY.")

    supabase_url = _origin(supabase_url, "SUPABASE_URL", production)
    if production and not app_base_url:
        raise AuthConfigurationError("Production requires APP_BASE_URL.")
    if app_base_url:
        app_base_url = _origin(app_base_url, "APP_BASE_URL", production)

    return AuthConfig(
        supabase_url=supabase_url,
        anon_key=anon_key,
        app_base_url=app_base_url or None,
        jwt_secret=jwt_secret,
    )


@lru_cache(maxsize=8)
def _jwks_client(url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(url, timeout=5, cache_jwk_set=True)


def verify_access_token(token: str, config: AuthConfig) -> dict:
    if not token or len(token) > 16_384:
        raise AuthenticationError("Invalid access token.")

    try:
        algorithm = jwt.get_unverified_header(token).get("alg")
        if algorithm == "HS256":
            if not config.jwt_secret:
                raise AuthenticationError("Legacy HS256 signing is not configured.")
            signing_key = config.jwt_secret
        elif algorithm in {"ES256", "ES384", "RS256", "RS384"}:
            try:
                signing_key = _jwks_client(config.jwks_url).get_signing_key_from_jwt(token).key
            except jwt.PyJWKClientConnectionError as exc:
                raise AuthServiceUnavailable("Could not reach the authentication signing-key service.") from exc
            except jwt.PyJWKClientError as exc:
                raise AuthenticationError("The access token signing key is invalid.") from exc
        else:
            raise AuthenticationError("Unsupported access token signing algorithm.")

        claims = jwt.decode(
            token,
            signing_key,
            algorithms=[algorithm],
            audience="authenticated",
            issuer=config.issuer,
            leeway=30,
            options={"require": ["exp", "iss", "aud", "sub", "role"]},
        )
    except AuthenticationError:
        raise
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid or expired access token.") from exc

    if claims.get("role") != "authenticated" or not isinstance(claims.get("sub"), str):
        raise AuthenticationError("The access token does not identify an authenticated user.")
    return claims
