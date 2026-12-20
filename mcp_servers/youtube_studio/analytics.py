"""Core YouTube Studio Analytics client, retention diagnostics, and Studio CSV parser."""

from __future__ import annotations

import csv
import datetime as dt
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


def parse_iso8601_duration(duration: str) -> int:
    """Parse YouTube ISO-8601 duration (e.g. 'PT1M8S', 'PT8M20S') into seconds."""
    if not duration:
        return 0
    m = ISO_DURATION_RE.match(duration.strip())
    if not m:
        return 0
    days = int(m.group("days") or 0)
    hours = int(m.group("hours") or 0)
    minutes = int(m.group("minutes") or 0)
    seconds = int(m.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def classify_video_format(duration_sec: int) -> str:
    """Classify video as 'short' (<= 180s) or 'long' (> 180s)."""
    return "short" if 0 < duration_sec <= 180 else "long"


def _date_range(days: int) -> tuple[str, str]:
    safe_days = max(1, min(int(days), 3650))
    end = dt.date.today()
    start = end - dt.timedelta(days=safe_days)
    return start.isoformat(), end.isoformat()


def _rows_to_dicts(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    headers = [h["name"] for h in response.get("columnHeaders", [])]
    rows = response.get("rows") or []
    return [dict(zip(headers, row)) for row in rows]


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).strip().replace(",", "").replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    return int(round(_safe_float(value, float(default))))


def analyze_retention_curve(
    points: List[Dict[str, Any]],
    duration_sec: int = 0,
) -> Dict[str, Any]:
    """Summarize a 100-point YouTube retention curve into actionable diagnostics."""
    if not points:
        return {
            "point_count": 0,
            "note": "No audience retention data yet (YouTube typically needs 48h+ and enough views).",
        }

    ordered = sorted(points, key=lambda p: float(p.get("elapsedVideoTimeRatio", 0.0)))

    def nearest(target_ratio: float) -> Optional[Dict[str, Any]]:
        if not ordered:
            return None
        best = min(
            ordered,
            key=lambda p: abs(float(p.get("elapsedVideoTimeRatio", 0.0)) - target_ratio),
        )
        r = float(best.get("elapsedVideoTimeRatio", 0.0))
        return {
            "elapsed_ratio": round(r, 3),
            "elapsed_sec": round(r * duration_sec, 1) if duration_sec else None,
            "watch_ratio_pct": round(float(best.get("audienceWatchRatio", 0.0)) * 100.0, 2),
            "relative_retention": round(float(best.get("relativeRetentionPerformance", 0.0)), 3),
        }

    hook_3s_target = (3.0 / duration_sec) if duration_sec >= 6 else 0.05
    hook_3s = nearest(min(0.25, max(0.01, hook_3s_target)))
    sec_30 = nearest(30.0 / duration_sec) if duration_sec >= 30 else None
    midpoint = nearest(0.50)
    near_end = nearest(0.95)

    early_drop = None
    mid_drop = None
    replay_spikes: List[Dict[str, Any]] = []

    if ordered and float(ordered[0].get("audienceWatchRatio", 0.0)) > 1.0:
        r0 = float(ordered[0].get("elapsedVideoTimeRatio", 0.0))
        w0 = float(ordered[0].get("audienceWatchRatio", 0.0))
        replay_spikes.append(
            {
                "from_ratio": round(r0, 3),
                "to_ratio": round(r0, 3),
                "from_sec": round(r0 * duration_sec, 1) if duration_sec else None,
                "to_sec": round(r0 * duration_sec, 1) if duration_sec else None,
                "delta_pct": 0.0,
                "watch_after_pct": round(w0 * 100.0, 2),
            }
        )

    for prev, curr in zip(ordered, ordered[1:]):
        r0 = float(prev.get("elapsedVideoTimeRatio", 0.0))
        r1 = float(curr.get("elapsedVideoTimeRatio", 0.0))
        w0 = float(prev.get("audienceWatchRatio", 0.0))
        w1 = float(curr.get("audienceWatchRatio", 0.0))
        delta = w1 - w0
        entry = {
            "from_ratio": round(r0, 3),
            "to_ratio": round(r1, 3),
            "from_sec": round(r0 * duration_sec, 1) if duration_sec else None,
            "to_sec": round(r1 * duration_sec, 1) if duration_sec else None,
            "delta_pct": round(delta * 100.0, 2),
            "watch_after_pct": round(w1 * 100.0, 2),
        }
        if delta < 0:
            if r1 <= 0.15:
                if early_drop is None or delta < early_drop["delta_pct"] / 100.0:
                    early_drop = entry
            else:
                if mid_drop is None or delta < mid_drop["delta_pct"] / 100.0:
                    mid_drop = entry
        if w1 > 1.0 or delta >= 0.03:
            replay_spikes.append(entry)

    rel_vals = [
        float(p["relativeRetentionPerformance"])
        for p in ordered
        if p.get("relativeRetentionPerformance") is not None
    ]
    avg_rel = round(sum(rel_vals) / len(rel_vals), 3) if rel_vals else None

    # Downsample curve to 11 checkpoints (0%, 10%, ..., 100%) for compact readable context
    checkpoints = [nearest(i / 10.0) for i in range(11)]

    return {
        "point_count": len(ordered),
        "duration_sec": duration_sec,
        "hook_3s": hook_3s,
        "sec_30": sec_30,
        "midpoint": midpoint,
        "near_end_95pct": near_end,
        "avg_relative_retention": avg_rel,
        "steepest_early_drop_0_to_15pct": early_drop,
        "steepest_mid_drop_after_15pct": mid_drop,
        "replay_spikes_count": len(replay_spikes),
        "top_replay_spikes": replay_spikes[:5],
        "decile_curve": checkpoints,
    }


def parse_studio_csv(csv_path: str | Path) -> Dict[str, Any]:
    """Parse an official YouTube Studio exported CSV (Table data / Reach / Shorts)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return {"file": str(path), "row_count": 0, "totals": None, "rows": []}

        raw_headers = [h.strip() for h in reader.fieldnames if h]
        header_map = {h.lower(): h for h in raw_headers}

        def pick(row: Dict[str, str], *candidates: str) -> Optional[str]:
            for cand in candidates:
                for low, orig in header_map.items():
                    if cand in low:
                        val = row.get(orig)
                        if val is not None and str(val).strip() != "":
                            return str(val).strip()
            return None

        totals = None
        parsed_rows: List[Dict[str, Any]] = []

        for raw in reader:
            content_id = pick(raw, "content")
            title = pick(raw, "video title", "title")
            if (content_id and content_id.lower() == "total") or (
                title and title.lower() == "total"
            ):
                totals = {
                    "views": _safe_int(pick(raw, "views")),
                    "engaged_views": _safe_int(pick(raw, "engaged views")),
                    "watch_hours": round(_safe_float(pick(raw, "watch time (hours)")), 2),
                    "subscribers": _safe_int(pick(raw, "subscribers")),
                    "impressions": _safe_int(pick(raw, "impressions")),
                    "ctr_pct": round(_safe_float(pick(raw, "click-through rate", "ctr")), 2),
                    "stayed_to_watch_pct": round(
                        _safe_float(pick(raw, "stayed to watch", "viewed (vs. swiped away)")),
                        2,
                    ),
                    "apv_pct": round(_safe_float(pick(raw, "average percentage viewed")), 2),
                }
                continue

            item: Dict[str, Any] = {
                "video_id": content_id,
                "title": title,
                "publish_time": pick(raw, "video publish time", "publish time"),
                "duration_sec": _safe_int(pick(raw, "duration")),
                "views": _safe_int(pick(raw, "views")),
                "engaged_views": _safe_int(pick(raw, "engaged views")),
                "watch_hours": round(_safe_float(pick(raw, "watch time (hours)")), 2),
                "subscribers": _safe_int(pick(raw, "subscribers")),
                "impressions": _safe_int(pick(raw, "impressions")),
                "ctr_pct": round(_safe_float(pick(raw, "click-through rate", "ctr")), 2),
                "shown_in_feed": _safe_int(pick(raw, "shown in feed")),
                "stayed_to_watch_pct": round(
                    _safe_float(pick(raw, "stayed to watch", "viewed (vs. swiped away)")),
                    2,
                ),
                "swiped_away_pct": round(_safe_float(pick(raw, "swiped away")), 2),
                "avd": pick(raw, "average view duration"),
                "apv_pct": round(_safe_float(pick(raw, "average percentage viewed")), 2),
                "likes": _safe_int(pick(raw, "likes")),
                "comments": _safe_int(pick(raw, "comments")),
                "shares": _safe_int(pick(raw, "shares")),
            }
            if item["stayed_to_watch_pct"] > 0 and item["swiped_away_pct"] == 0:
                item["swiped_away_pct"] = round(100.0 - item["stayed_to_watch_pct"], 2)
            parsed_rows.append(item)

    return {
        "file": str(path),
        "columns_detected": raw_headers,
        "row_count": len(parsed_rows),
        "totals": totals,
        "rows": parsed_rows,
    }


class YouTubeStudioClient:
    """Read-only wrapper over YouTube Data API v3 + YouTube Analytics API v2."""

    def __init__(self, youtube: Any, yt_analytics: Any):
        self.youtube = youtube
        self.yt_analytics = yt_analytics

    def _query_analytics(self, **kwargs: Any) -> Dict[str, Any]:
        """Run youtubeAnalytics.reports.query with graceful fallback if engagedViews unsupported."""
        try:
            return self.yt_analytics.reports().query(**kwargs).execute()
        except Exception as exc:
            metrics = kwargs.get("metrics", "")
            if "engagedViews" in metrics:
                fallback_metrics = ",".join(
                    m for m in metrics.split(",") if m.strip() != "engagedViews"
                )
                retry_kwargs = dict(kwargs, metrics=fallback_metrics)
                return self.yt_analytics.reports().query(**retry_kwargs).execute()
            raise exc

    def get_auth_status(self) -> Dict[str, Any]:
        resp = (
            self.youtube.channels()
            .list(part="snippet,statistics,contentDetails", mine=True)
            .execute()
        )
        items = resp.get("items") or []
        if not items:
            return {"authenticated": True, "channel": None}
        ch = items[0]
        snippet = ch.get("snippet", {})
        stats = ch.get("statistics", {})
        return {
            "authenticated": True,
            "read_only": True,
            "channel_id": ch.get("id"),
            "channel_title": snippet.get("title"),
            "custom_url": snippet.get("customUrl"),
            "subscribers": _safe_int(stats.get("subscriberCount")),
            "total_views": _safe_int(stats.get("viewCount")),
            "video_count": _safe_int(stats.get("videoCount")),
        }

    def get_channel_overview(self, days: int = 28) -> Dict[str, Any]:
        start_date, end_date = _date_range(days)
        metrics = (
            "views,engagedViews,estimatedMinutesWatched,averageViewDuration,"
            "averageViewPercentage,subscribersGained,subscribersLost,likes,comments,shares"
        )
        summary_resp = self._query_analytics(
            ids="channel==MINE",
            startDate=start_date,
            endDate=end_date,
            metrics=metrics,
        )
        summary_rows = _rows_to_dicts(summary_resp)
        totals = summary_rows[0] if summary_rows else {}

        daily_resp = self._query_analytics(
            ids="channel==MINE",
            startDate=start_date,
            endDate=end_date,
            metrics="views,estimatedMinutesWatched,subscribersGained",
            dimensions="day",
            sort="day",
        )
        daily = _rows_to_dicts(daily_resp)

        watch_hours = round(_safe_float(totals.get("estimatedMinutesWatched")) / 60.0, 2)
        net_subs = _safe_int(totals.get("subscribersGained")) - _safe_int(
            totals.get("subscribersLost")
        )
        return {
            "period": {"start_date": start_date, "end_date": end_date, "days": days},
            "totals": {
                "views": _safe_int(totals.get("views")),
                "engaged_views": _safe_int(totals.get("engagedViews"))
                if "engagedViews" in totals
                else None,
                "watch_hours": watch_hours,
                "average_view_duration_sec": round(_safe_float(totals.get("averageViewDuration")), 1),
                "average_view_percentage": round(_safe_float(totals.get("averageViewPercentage")), 2),
                "subscribers_gained": _safe_int(totals.get("subscribersGained")),
                "subscribers_lost": _safe_int(totals.get("subscribersLost")),
                "net_subscribers": net_subs,
                "likes": _safe_int(totals.get("likes")),
                "comments": _safe_int(totals.get("comments")),
                "shares": _safe_int(totals.get("shares")),
            },
            "daily_trend_last_14d": daily[-14:],
        }

    def list_videos(self, limit: int = 25, format_filter: str = "all") -> Dict[str, Any]:
        safe_limit = max(1, min(int(limit), 50))
        ch_resp = (
            self.youtube.channels()
            .list(part="contentDetails", mine=True)
            .execute()
        )
        items = ch_resp.get("items") or []
        if not items:
            return {"count": 0, "videos": []}
        uploads_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]

        pl_resp = (
            self.youtube.playlistItems()
            .list(part="contentDetails", playlistId=uploads_id, maxResults=safe_limit)
            .execute()
        )
        video_ids = [
            it["contentDetails"]["videoId"]
            for it in (pl_resp.get("items") or [])
            if it.get("contentDetails", {}).get("videoId")
        ]
        if not video_ids:
            return {"count": 0, "videos": []}

        v_resp = (
            self.youtube.videos()
            .list(part="snippet,contentDetails,statistics", id=",".join(video_ids))
            .execute()
        )
        videos: List[Dict[str, Any]] = []
        for v in v_resp.get("items") or []:
            dur_sec = parse_iso8601_duration(v.get("contentDetails", {}).get("duration", ""))
            vfmt = classify_video_format(dur_sec)
            if format_filter in ("short", "long") and vfmt != format_filter:
                continue
            snippet = v.get("snippet", {})
            stats = v.get("statistics", {})
            videos.append(
                {
                    "video_id": v.get("id"),
                    "title": snippet.get("title"),
                    "published_at": snippet.get("publishedAt"),
                    "duration_sec": dur_sec,
                    "format": vfmt,
                    "views": _safe_int(stats.get("viewCount")),
                    "likes": _safe_int(stats.get("likeCount")),
                    "comments": _safe_int(stats.get("commentCount")),
                }
            )
        return {"count": len(videos), "format_filter": format_filter, "videos": videos}

    def _get_video_metadata(self, video_id: str) -> Dict[str, Any]:
        resp = (
            self.youtube.videos()
            .list(part="snippet,contentDetails,statistics", id=video_id)
            .execute()
        )
        items = resp.get("items") or []
        if not items:
            raise ValueError(f"Video not found: {video_id}")
        v = items[0]
        dur_sec = parse_iso8601_duration(v.get("contentDetails", {}).get("duration", ""))
        snippet = v.get("snippet", {})
        stats = v.get("statistics", {})
        return {
            "video_id": v.get("id"),
            "title": snippet.get("title"),
            "published_at": snippet.get("publishedAt"),
            "duration_sec": dur_sec,
            "format": classify_video_format(dur_sec),
            "tags": snippet.get("tags") or [],
            "public_views": _safe_int(stats.get("viewCount")),
            "public_likes": _safe_int(stats.get("likeCount")),
            "public_comments": _safe_int(stats.get("commentCount")),
        }

    def get_video_deep_dive(self, video_id: str, days: int = 90) -> Dict[str, Any]:
        meta = self._get_video_metadata(video_id)
        start_date, end_date = _date_range(days)
        metrics = (
            "views,engagedViews,estimatedMinutesWatched,averageViewDuration,"
            "averageViewPercentage,subscribersGained,subscribersLost,likes,comments,shares"
        )
        a_resp = self._query_analytics(
            ids="channel==MINE",
            startDate=start_date,
            endDate=end_date,
            metrics=metrics,
            filters=f"video=={video_id}",
        )
        rows = _rows_to_dicts(a_resp)
        stats = rows[0] if rows else {}

        t_resp = self._query_analytics(
            ids="channel==MINE",
            startDate=start_date,
            endDate=end_date,
            metrics="views,estimatedMinutesWatched",
            dimensions="insightTrafficSourceType",
            filters=f"video=={video_id}",
            sort="-views",
        )
        traffic = _rows_to_dicts(t_resp)

        views = _safe_int(stats.get("views")) or meta["public_views"]
        engaged = _safe_int(stats.get("engagedViews")) if "engagedViews" in stats else None
        subs_gained = _safe_int(stats.get("subscribersGained"))
        likes = _safe_int(stats.get("likes")) or meta["public_likes"]

        return {
            "metadata": meta,
            "period": {"start_date": start_date, "end_date": end_date, "days": days},
            "analytics": {
                "views": views,
                "engaged_views": engaged,
                "engaged_ratio_pct": round((engaged / views) * 100.0, 2)
                if engaged is not None and views > 0
                else None,
                "watch_hours": round(_safe_float(stats.get("estimatedMinutesWatched")) / 60.0, 2),
                "average_view_duration_sec": round(_safe_float(stats.get("averageViewDuration")), 1),
                "average_view_percentage": round(_safe_float(stats.get("averageViewPercentage")), 2),
                "subscribers_gained": subs_gained,
                "subs_per_1k_views": round((subs_gained / views) * 1000.0, 2) if views > 0 else 0.0,
                "likes": likes,
                "like_rate_pct": round((likes / views) * 100.0, 2) if views > 0 else 0.0,
                "comments": _safe_int(stats.get("comments")) or meta["public_comments"],
                "shares": _safe_int(stats.get("shares")),
            },
            "traffic_sources": traffic,
            "api_note": "Impressions, CTR %, and Shorts Stayed-to-Watch % are Studio-UI-only; use yt_parse_studio_csv for those.",
        }

    def get_retention_curve(self, video_id: str, days: int = 90) -> Dict[str, Any]:
        meta = self._get_video_metadata(video_id)
        start_date, end_date = _date_range(days)
        resp = self._query_analytics(
            ids="channel==MINE",
            startDate=start_date,
            endDate=end_date,
            metrics="audienceWatchRatio,relativeRetentionPerformance",
            dimensions="elapsedVideoTimeRatio",
            filters=f"video=={video_id}",
            sort="elapsedVideoTimeRatio",
        )
        points = _rows_to_dicts(resp)
        summary = analyze_retention_curve(points, duration_sec=meta["duration_sec"])
        return {
            "video_id": video_id,
            "title": meta["title"],
            "format": meta["format"],
            "retention": summary,
        }

    def get_traffic_and_search(self, video_id: str = "", days: int = 28) -> Dict[str, Any]:
        start_date, end_date = _date_range(days)
        base_filter = f"video=={video_id}" if video_id else None

        src_kwargs: Dict[str, Any] = {
            "ids": "channel==MINE",
            "startDate": start_date,
            "endDate": end_date,
            "metrics": "views,estimatedMinutesWatched",
            "dimensions": "insightTrafficSourceType",
            "sort": "-views",
        }
        if base_filter:
            src_kwargs["filters"] = base_filter
        sources = _rows_to_dicts(self._query_analytics(**src_kwargs))

        search_filter = (
            f"insightTrafficSourceType==YT_SEARCH;video=={video_id}"
            if video_id
            else "insightTrafficSourceType==YT_SEARCH"
        )
        search_terms = _rows_to_dicts(
            self._query_analytics(
                ids="channel==MINE",
                startDate=start_date,
                endDate=end_date,
                metrics="views,estimatedMinutesWatched",
                dimensions="insightTrafficSourceDetail",
                filters=search_filter,
                sort="-views",
                maxResults=20,
            )
        )
        return {
            "scope": f"video:{video_id}" if video_id else "channel",
            "period": {"start_date": start_date, "end_date": end_date, "days": days},
            "traffic_sources": sources,
            "top_search_terms": search_terms,
        }

    def compare_videos(
        self, video_id_a: str, video_id_b: str, days: int = 90
    ) -> Dict[str, Any]:
        a = self.get_video_deep_dive(video_id_a, days=days)
        b = self.get_video_deep_dive(video_id_b, days=days)
        ret_a = self.get_retention_curve(video_id_a, days=days)["retention"]
        ret_b = self.get_retention_curve(video_id_b, days=days)["retention"]

        aa, ba = a["analytics"], b["analytics"]
        apv_delta = round(aa["average_view_percentage"] - ba["average_view_percentage"], 2)
        avd_delta = round(aa["average_view_duration_sec"] - ba["average_view_duration_sec"], 1)
        subs_rate_delta = round(aa["subs_per_1k_views"] - ba["subs_per_1k_views"], 2)

        hook_a = (ret_a.get("hook_3s") or {}).get("watch_ratio_pct")
        hook_b = (ret_b.get("hook_3s") or {}).get("watch_ratio_pct")
        hook_delta = (
            round(hook_a - hook_b, 2)
            if hook_a is not None and hook_b is not None
            else None
        )

        flags: List[str] = []
        if hook_delta is not None and abs(hook_delta) >= 8.0:
            winner = "A" if hook_delta > 0 else "B"
            flags.append(f"HOOK_GAP_0_3S: Video {winner} leads by {abs(hook_delta):.1f} pts at 0:03.")
        if abs(apv_delta) >= 10.0:
            winner = "A" if apv_delta > 0 else "B"
            flags.append(f"RETENTION_GAP: Video {winner} leads APV by {abs(apv_delta):.1f} pts.")
        if abs(subs_rate_delta) >= 0.5:
            winner = "A" if subs_rate_delta > 0 else "B"
            flags.append(
                f"SUB_CONVERSION_GAP: Video {winner} converts +{abs(subs_rate_delta):.2f} more subs/1K views."
            )

        return {
            "video_a": {
                "video_id": video_id_a,
                "title": a["metadata"]["title"],
                "format": a["metadata"]["format"],
                "analytics": aa,
                "hook_3s_pct": hook_a,
                "sec_30_pct": (ret_a.get("sec_30") or {}).get("watch_ratio_pct"),
            },
            "video_b": {
                "video_id": video_id_b,
                "title": b["metadata"]["title"],
                "format": b["metadata"]["format"],
                "analytics": ba,
                "hook_3s_pct": hook_b,
                "sec_30_pct": (ret_b.get("sec_30") or {}).get("watch_ratio_pct"),
            },
            "deltas_a_minus_b": {
                "views": aa["views"] - ba["views"],
                "avd_sec": avd_delta,
                "apv_pct": apv_delta,
                "hook_3s_pct": hook_delta,
                "subs_per_1k_views": subs_rate_delta,
            },
            "diagnostic_flags": flags,
        }

    def get_top_comments(self, video_id: str, limit: int = 20) -> Dict[str, Any]:
        safe_limit = max(1, min(int(limit), 50))
        resp = (
            self.youtube.commentThreads()
            .list(
                part="snippet",
                videoId=video_id,
                order="relevance",
                maxResults=safe_limit,
                textFormat="plainText",
            )
            .execute()
        )
        comments: List[Dict[str, Any]] = []
        for item in resp.get("items") or []:
            top = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
            comments.append(
                {
                    "author": top.get("authorDisplayName"),
                    "text": top.get("textDisplay"),
                    "likes": _safe_int(top.get("likeCount")),
                    "published_at": top.get("publishedAt"),
                    "reply_count": _safe_int(item.get("snippet", {}).get("totalReplyCount")),
                }
            )
        return {"video_id": video_id, "count": len(comments), "comments": comments}
