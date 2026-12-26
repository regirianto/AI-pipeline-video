#!/usr/bin/env python3
"""
Public Competitor Outlier Collector for yt-viral/swipe.py ($0, Read-Only API).

Collects public recent video stats (title, views, duration, URL) from curated
benchmark documentary channels via official YouTube Data API v3 (never scrapes
logged-in sessions) and passes the output directly into .agents/skills/yt-viral/swipe.py
to rank proven 2.5x+ outlier topics before writing new episodes.

Usage:
  python scripts/collect_niche_outliers.py
  python scripts/collect_niche_outliers.py --handles @Astrumspace @PrimalSpace @LEMMiNO --long-only --min 2.5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HANDLES = [
    "@Astrumspace",
    "@PrimalSpace",
    "@LEMMiNO",
    "@OceanlinerDesigns",
    "@BrickImmortar",
    "@neoexplains",
]


def parse_iso8601_duration(raw: str) -> int:
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", str(raw or "").strip())
    if not m:
        return 0
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)


def _build_readonly_youtube_client(api_key: str = ""):
    from googleapiclient.discovery import build

    key = (api_key or os.environ.get("YOUTUBE_API_KEY") or "").strip()
    if key:
        return build("youtube", "v3", developerKey=key, cache_discovery=False)

    mcp_dir = ROOT / "mcp_servers" / "youtube_studio"
    if str(mcp_dir) not in sys.path:
        sys.path.insert(0, str(mcp_dir))
    import auth as yt_auth  # type: ignore

    youtube, _analytics = yt_auth.build_youtube_services()
    return youtube


def fetch_channel_public_videos(
    youtube: Any,
    handle_or_id: str,
    per_channel: int = 15,
    long_only: bool = False,
) -> List[Dict[str, Any]]:
    """Fetch public recent uploads for one YouTube channel handle (@...) or UC... ID."""
    target = handle_or_id.strip()
    if target.startswith("UC") and len(target) >= 20:
        ch_resp = youtube.channels().list(part="snippet,contentDetails", id=target).execute()
    else:
        handle = target if target.startswith("@") else f"@{target}"
        ch_resp = youtube.channels().list(part="snippet,contentDetails", forHandle=handle).execute()

    items = ch_resp.get("items") or []
    if not items:
        return []
    ch = items[0]
    ch_title = (ch.get("snippet") or {}).get("title") or target
    uploads_pl = ((ch.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
    if not uploads_pl:
        return []

    pl_resp = youtube.playlistItems().list(
        part="contentDetails",
        playlistId=uploads_pl,
        maxResults=min(50, max(4, int(per_channel) * (2 if long_only else 1))),
    ).execute()
    vid_ids = [
        (it.get("contentDetails") or {}).get("videoId")
        for it in (pl_resp.get("items") or [])
    ]
    vid_ids = [v for v in vid_ids if v]
    if not vid_ids:
        return []

    rows: List[Dict[str, Any]] = []
    for i in range(0, len(vid_ids), 50):
        batch = vid_ids[i : i + 50]
        v_resp = youtube.videos().list(
            part="snippet,statistics,contentDetails",
            id=",".join(batch),
        ).execute()
        for v in v_resp.get("items") or []:
            vid = v["id"]
            snip = v.get("snippet") or {}
            stats = v.get("statistics") or {}
            cd = v.get("contentDetails") or {}
            dur = parse_iso8601_duration(cd.get("duration", ""))
            if long_only and dur < 180:
                continue
            rows.append({
                "channel": ch_title,
                "title": snip.get("title", ""),
                "views": int(stats.get("viewCount", 0) or 0),
                "url": f"https://www.youtube.com/watch?v={vid}",
                "duration": dur,
                "published_at": snip.get("publishedAt", ""),
            })
            if len(rows) >= per_channel:
                break
    return rows


def collect_outliers(
    handles: List[str],
    out_json: Path,
    per_channel: int = 15,
    long_only: bool = True,
    api_key: str = "",
) -> List[Dict[str, Any]]:
    youtube = _build_readonly_youtube_client(api_key=api_key)
    all_rows: List[Dict[str, Any]] = []
    for h in handles:
        try:
            vids = fetch_channel_public_videos(youtube, h, per_channel=per_channel, long_only=long_only)
            print(f"  [collect] {h:<22} -> {len(vids)} public video(s)")
            all_rows.extend(vids)
        except Exception as exc:
            print(f"  [warn] failed to collect {h}: {exc}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    return all_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect public niche videos & rank outliers via yt-viral/swipe.py")
    parser.add_argument("--handles", nargs="+", default=DEFAULT_HANDLES, help="Channel @handles or UC... IDs")
    parser.add_argument("--per-channel", type=int, default=15, help="Videos to collect per channel (>= 4)")
    parser.add_argument("--long-only", action="store_true", default=True, help="Filter to >=3-min Long-Form videos")
    parser.add_argument("--all-formats", action="store_true", help="Include Shorts as well as Long-Form")
    parser.add_argument("--min", dest="min_mult", type=float, default=2.5, help="Minimum outlier multiple for swipe.py")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "research" / "niche_collected.json"))
    parser.add_argument("--no-swipe", action="store_true", help="Only save JSON without calling swipe.py")
    args = parser.parse_args()

    out_path = Path(args.out)
    rows = collect_outliers(
        handles=args.handles,
        out_json=out_path,
        per_channel=args.per_channel,
        long_only=(not args.all_formats),
    )
    print(f"Saved {len(rows)} public videos -> {out_path}")
    if not args.no_swipe and rows:
        swipe_py = ROOT / ".agents" / "skills" / "yt-viral" / "swipe.py"
        subprocess.run([sys.executable, str(swipe_py), str(out_path), "--min", str(args.min_mult)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
