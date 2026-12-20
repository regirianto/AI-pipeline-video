"""Local Read-Only YouTube Studio Analytics MCP Server (mcp 2.x stdio)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

# Ensure sibling imports work when spawned directly by path from mcp_config.json
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mcp.server.mcpserver import MCPServer

from analytics import YouTubeStudioClient, parse_studio_csv
from auth import AuthNotReadyError, build_youtube_services, get_oauth_paths

mcp = MCPServer(
    name="youtube-studio",
    instructions=(
        "Read-only YouTube Studio analytics server backed by official YouTube Data API v3, "
        "YouTube Analytics API v2, and an official YouTube Studio CSV export parser."
    ),
)


def _client() -> YouTubeStudioClient:
    youtube, yt_analytics = build_youtube_services()
    return YouTubeStudioClient(youtube, yt_analytics)


def _safe_call(fn, *args, **kwargs) -> Dict[str, Any]:
    try:
        return fn(*args, **kwargs)
    except AuthNotReadyError as exc:
        return {"error": "AUTH_NOT_READY", "message": str(exc)}
    except FileNotFoundError as exc:
        return {"error": "FILE_NOT_FOUND", "message": str(exc)}
    except Exception as exc:
        return {"error": type(exc).__name__, "message": str(exc)}


@mcp.tool()
def yt_auth_status() -> Dict[str, Any]:
    """Verify read-only YouTube OAuth token status and connected channel info."""
    oauth_dir, client_secret, token_path = get_oauth_paths()
    if not token_path.is_file():
        return {
            "authenticated": False,
            "oauth_dir": str(oauth_dir),
            "client_secret_found": client_secret is not None,
            "token_found": False,
            "next_step": f"Run once in terminal: python \"{_THIS_DIR / 'auth.py'}\"",
        }
    return _safe_call(lambda: _client().get_auth_status())


@mcp.tool()
def yt_channel_overview(days: int = 28) -> Dict[str, Any]:
    """Get channel-wide views, engagedViews, watch hours, net subs, and 14-day daily trend."""
    return _safe_call(lambda: _client().get_channel_overview(days=days))


@mcp.tool()
def yt_list_videos(limit: int = 25, format_filter: str = "all") -> Dict[str, Any]:
    """List channel uploads classified as 'short' or 'long'. format_filter: all|short|long."""
    return _safe_call(
        lambda: _client().list_videos(limit=limit, format_filter=format_filter)
    )


@mcp.tool()
def yt_video_deep_dive(video_id: str, days: int = 90) -> Dict[str, Any]:
    """Get complete analytics scorecard + traffic sources for a single YouTube video_id."""
    return _safe_call(lambda: _client().get_video_deep_dive(video_id=video_id, days=days))


@mcp.tool()
def yt_retention_curve(video_id: str, days: int = 90) -> Dict[str, Any]:
    """Fetch 100-point audienceWatchRatio curve and auto-detect 0:03 hook, 0:30 hold, drop-offs, and replay spikes."""
    return _safe_call(lambda: _client().get_retention_curve(video_id=video_id, days=days))


@mcp.tool()
def yt_traffic_and_search(video_id: str = "", days: int = 28) -> Dict[str, Any]:
    """Get traffic source breakdown (SHORTS, RELATED_VIDEO, YT_SEARCH, BROWSE, etc.) and top search queries."""
    return _safe_call(
        lambda: _client().get_traffic_and_search(video_id=video_id, days=days)
    )


@mcp.tool()
def yt_compare_videos(video_id_a: str, video_id_b: str, days: int = 90) -> Dict[str, Any]:
    """Side-by-side A/B diagnostic comparing retention, hook hold, APV, sub conversion, and traffic."""
    return _safe_call(
        lambda: _client().compare_videos(
            video_id_a=video_id_a, video_id_b=video_id_b, days=days
        )
    )


@mcp.tool()
def yt_top_comments(video_id: str, limit: int = 20) -> Dict[str, Any]:
    """Fetch top viewer comments on a video to mine sequel ideas and audience questions."""
    return _safe_call(lambda: _client().get_top_comments(video_id=video_id, limit=limit))


@mcp.tool()
def yt_parse_studio_csv(csv_path: str) -> Dict[str, Any]:
    """Parse an official YouTube Studio exported CSV to extract Impressions, CTR %, and Shorts Stayed-to-Watch %."""
    return _safe_call(parse_studio_csv, csv_path)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
