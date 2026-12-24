# GeneWeaver sign-in setup

GeneWeaver uses Supabase Auth for email/password, Google, and LinkedIn sign-in. Passwords and social-provider credentials are handled by Supabase; the GeneWeaver server only verifies Supabase access tokens before serving sequence APIs.

## Configure Supabase

1. Create a Supabase project. Enable email/password sign-in and email confirmation.
2. In **Authentication → Sign In / Providers**, enable Google and LinkedIn (OIDC). Configure each provider's client ID and secret in Supabase, not in this repository.
3. Register the Supabase callback URL shown by the dashboard with each social provider. It normally has the form `https://<project-ref>.supabase.co/auth/v1/callback`.
4. Set the Supabase site URL to the public GeneWeaver HTTPS origin and add that origin to the allowed redirect URLs. Add `http://127.0.0.1:8765/` only for local development.
5. Prefer an asymmetric JWT signing key. If the project still uses legacy HS256 signing, set its JWT secret in `SUPABASE_JWT_SECRET`.

## Configure the app

Install the web dependencies with `python -m pip install -r requirements-web.txt`. Copy `.env.example` to `.env` for local development, fill in the Supabase URL and publishable/anon key to enable sign-in, and set `APP_BASE_URL` to `http://127.0.0.1:8765`. For public hosting, use the production values described below through the host's secret/environment configuration. Never commit `.env`, a service-role key, or OAuth client secrets.

For a public deployment, set `APP_ENV=production`, `HOST=0.0.0.0`, `APP_BASE_URL` to the exact HTTPS origin, and set `SUPABASE_URL` and `SUPABASE_ANON_KEY` from the Supabase project. Run the app behind a TLS-terminating reverse proxy. Production startup fails closed when the auth configuration is incomplete.

Run locally with `python web_app.py`. In development, if no Supabase settings are present, the existing local-only workspace remains available without sign-in. Once configured, the sign-in page is enabled and all search and workflow APIs require a verified user access token.
