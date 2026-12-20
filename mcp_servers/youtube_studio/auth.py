"""OAuth 2.0 read-only authentication helper for YouTube Studio Analytics MCP.

Strictly read-only scopes:
  - https://www.googleapis.com/auth/youtube.readonly
  - https://www.googleapis.com/auth/yt-analytics.readonly

Run directly once to sign in via local browser:
  python ai-video-pipeline/mcp_servers/youtube_studio/auth.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple

SCOPES = [
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

DEFAULT_OAUTH_DIR = (
    Path(__file__).resolve().parents[2] / ".secrets" / "youtube_oauth"
)


class AuthNotReadyError(RuntimeError):
    """Raised when OAuth credentials or token are missing/expired in headless MCP mode."""


def get_oauth_paths(oauth_dir: str | Path | None = None) -> Tuple[Path, Path | None, Path]:
    """Return (oauth_dir, client_secret_path_or_none, token_path).

    Auto-detects either `client_secret.json` or Google's default downloaded
    `client_secret_*.json` filename inside oauth_dir.
    """
    base = Path(oauth_dir or os.environ.get("YOUTUBE_OAUTH_DIR") or DEFAULT_OAUTH_DIR)
    token_path = base / "token.json"

    exact = base / "client_secret.json"
    if exact.is_file():
        client_secret: Path | None = exact
    elif base.is_dir():
        matches = sorted(base.glob("client_secret*.json"))
        client_secret = matches[0] if matches else None
    else:
        client_secret = None

    return base, client_secret, token_path


def load_credentials(
    oauth_dir: str | Path | None = None,
    allow_interactive: bool = False,
):
    """Load valid Google OAuth 2.0 Credentials, refreshing automatically when possible."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    base, client_secret, token_path = get_oauth_paths(oauth_dir)
    creds = None

    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            base.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except Exception as exc:
            if not allow_interactive:
                raise AuthNotReadyError(
                    f"OAuth token expired and refresh failed ({exc}). "
                    f"Re-authenticate once by running: python \"{Path(__file__).resolve()}\""
                ) from exc

    if not allow_interactive:
        if client_secret is None:
            raise AuthNotReadyError(
                f"Missing Google OAuth client_secret.json in {base}. "
                f"See SETUP_GUIDE.md, download Desktop OAuth JSON there, then run: "
                f"python \"{Path(__file__).resolve()}\""
            )
        raise AuthNotReadyError(
            f"OAuth token not found at {token_path}. "
            f"Run once in terminal to sign in: python \"{Path(__file__).resolve()}\""
        )

    if client_secret is None:
        base.mkdir(parents=True, exist_ok=True)
        raise AuthNotReadyError(
            f"No client_secret*.json found inside {base}. "
            f"Download Desktop App OAuth JSON from Google Cloud Console and save it there first."
        )

    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    base.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def build_youtube_services(oauth_dir: str | Path | None = None):
    """Build read-only (youtube_data_v3, youtube_analytics_v2) API clients."""
    from googleapiclient.discovery import build

    creds = load_credentials(oauth_dir=oauth_dir, allow_interactive=False)
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
    yt_analytics = build("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)
    return youtube, yt_analytics


def main() -> int:
    """Interactive CLI entrypoint to authorize read-only YouTube Studio access."""
    base, client_secret, token_path = get_oauth_paths()
    print(f"[youtube-studio-auth] OAuth folder: {base}")
    if client_secret is None:
        base.mkdir(parents=True, exist_ok=True)
        print(
            "[youtube-studio-auth] ERROR: client_secret.json not found.\n"
            f"  1. Follow {Path(__file__).with_name('SETUP_GUIDE.md')}\n"
            f"  2. Save your Google Desktop OAuth JSON into: {base}\n"
            "  3. Re-run this script."
        )
        return 1

    print(f"[youtube-studio-auth] Using client file: {client_secret.name}")
    print("[youtube-studio-auth] Opening browser for READ-ONLY YouTube authorization...")
    creds = load_credentials(allow_interactive=True)

    from googleapiclient.discovery import build

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
    resp = youtube.channels().list(part="snippet,statistics", mine=True).execute()
    items = resp.get("items") or []
    if not items:
        print("[youtube-studio-auth] Authorized, but no YouTube channel found on this account.")
        return 0

    ch = items[0]
    snippet = ch.get("snippet", {})
    stats = ch.get("statistics", {})
    print(f"[youtube-studio-auth] SUCCESS! Saved token to: {token_path}")
    print(f"  Channel : {snippet.get('title', 'Unknown')} ({ch.get('id', '')})")
    print(f"  Subs    : {stats.get('subscriberCount', 'hidden')}")
    print(f"  Videos  : {stats.get('videoCount', '0')}")
    print("  Scopes  : youtube.readonly, yt-analytics.readonly (READ-ONLY)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
