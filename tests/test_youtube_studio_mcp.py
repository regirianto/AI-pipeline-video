"""Unit tests for the local Read-Only YouTube Studio Analytics MCP server."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

MCP_DIR = Path(__file__).resolve().parents[1] / "mcp_servers" / "youtube_studio"
if str(MCP_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_DIR))

import analytics  # noqa: E402
import auth  # noqa: E402
import server  # noqa: E402


class _FakeReq:
    def __init__(self, payload):
        self._payload = payload

    def execute(self):
        return self._payload


class TestYouTubeStudioMCP(unittest.TestCase):
    def test_iso8601_duration_and_format_classification(self):
        self.assertEqual(analytics.parse_iso8601_duration("PT53S"), 53)
        self.assertEqual(analytics.parse_iso8601_duration("PT1M8S"), 68)
        self.assertEqual(analytics.parse_iso8601_duration("PT8M20S"), 500)
        self.assertEqual(analytics.parse_iso8601_duration("PT1H2M3S"), 3723)
        self.assertEqual(analytics.classify_video_format(68), "short")
        self.assertEqual(analytics.classify_video_format(180), "short")
        self.assertEqual(analytics.classify_video_format(500), "long")

    def test_retention_curve_analysis_detects_hook_drops_and_replays(self):
        points = [
            {"elapsedVideoTimeRatio": 0.01, "audienceWatchRatio": 1.05, "relativeRetentionPerformance": 0.85},
            {"elapsedVideoTimeRatio": 0.05, "audienceWatchRatio": 0.88, "relativeRetentionPerformance": 0.80},
            {"elapsedVideoTimeRatio": 0.10, "audienceWatchRatio": 0.84, "relativeRetentionPerformance": 0.78},
            {"elapsedVideoTimeRatio": 0.44, "audienceWatchRatio": 0.83, "relativeRetentionPerformance": 0.82},
            {"elapsedVideoTimeRatio": 0.50, "audienceWatchRatio": 0.81, "relativeRetentionPerformance": 0.80},
            {"elapsedVideoTimeRatio": 0.60, "audienceWatchRatio": 0.65, "relativeRetentionPerformance": 0.65},
            {"elapsedVideoTimeRatio": 0.95, "audienceWatchRatio": 0.58, "relativeRetentionPerformance": 0.75},
        ]
        summary = analytics.analyze_retention_curve(points, duration_sec=68)
        self.assertEqual(summary["point_count"], 7)
        self.assertEqual(summary["hook_3s"]["watch_ratio_pct"], 88.0)
        self.assertEqual(summary["sec_30"]["watch_ratio_pct"], 83.0)
        self.assertEqual(summary["steepest_early_drop_0_to_15pct"]["delta_pct"], -17.0)
        self.assertEqual(summary["steepest_mid_drop_after_15pct"]["delta_pct"], -16.0)
        self.assertGreaterEqual(summary["replay_spikes_count"], 1)

    def test_parse_studio_csv_extracts_ctr_impressions_and_stayed_to_watch(self):
        csv_content = (
            "\ufeffContent,Video title,Video publish time,Duration,Views,Engaged views,"
            "Watch time (hours),Subscribers,Impressions,Impressions click-through rate (%),"
            "Stayed to watch (%),Average percentage viewed (%)\n"
            "Total,,,,56957,29625,488.6,56,1000,4.5,65.0,83.5\n"
            "abc123,The 1982 Probe Still Sitting on Venus,Dec 16 2026,68,56600,29500,487.3,56,0,0,66.3,84.0\n"
            "def456,What If Your Tether Snaps at 17500 MPH?,Dec 19 2026,53,357,125,1.3,0,0,0,37.9,66.0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "Table data.csv"
            p.write_text(csv_content, encoding="utf-8")
            parsed = analytics.parse_studio_csv(p)
            self.assertEqual(parsed["row_count"], 2)
            self.assertEqual(parsed["totals"]["views"], 56957)
            self.assertEqual(parsed["rows"][0]["video_id"], "abc123")
            self.assertEqual(parsed["rows"][0]["stayed_to_watch_pct"], 66.3)
            self.assertEqual(parsed["rows"][0]["swiped_away_pct"], 33.7)
            self.assertEqual(parsed["rows"][1]["stayed_to_watch_pct"], 37.9)
            self.assertEqual(parsed["rows"][1]["swiped_away_pct"], 62.1)

    def test_client_compare_videos_and_engaged_views_fallback(self):
        yt = MagicMock()
        yta = MagicMock()

        def fake_videos_list(**kwargs):
            vid = kwargs["id"]
            if vid == "vidA":
                return _FakeReq(
                    {
                        "items": [
                            {
                                "id": "vidA",
                                "snippet": {"title": "Venera 13", "publishedAt": "2026-12-16T08:00:00Z"},
                                "contentDetails": {"duration": "PT1M8S"},
                                "statistics": {"viewCount": "56600", "likeCount": "658", "commentCount": "20"},
                            }
                        ]
                    }
                )
            return _FakeReq(
                {
                    "items": [
                        {
                            "id": "vidB",
                            "snippet": {"title": "SAFER Tether", "publishedAt": "2026-12-19T13:30:00Z"},
                            "contentDetails": {"duration": "PT53S"},
                            "statistics": {"viewCount": "357", "likeCount": "7", "commentCount": "1"},
                        }
                    ]
                }
            )

        yt.videos.return_value.list.side_effect = fake_videos_list

        def fake_query(**kwargs):
            metrics = kwargs.get("metrics", "")
            filt = kwargs.get("filters", "")
            if "engagedViews" in metrics:
                raise RuntimeError("engagedViews unsupported in mock test")
            if kwargs.get("dimensions") == "elapsedVideoTimeRatio":
                if "vidA" in filt:
                    return _FakeReq(
                        {
                            "columnHeaders": [
                                {"name": "elapsedVideoTimeRatio"},
                                {"name": "audienceWatchRatio"},
                                {"name": "relativeRetentionPerformance"},
                            ],
                            "rows": [[0.04, 0.92, 0.85], [0.44, 0.83, 0.88]],
                        }
                    )
                return _FakeReq(
                    {
                        "columnHeaders": [
                            {"name": "elapsedVideoTimeRatio"},
                            {"name": "audienceWatchRatio"},
                            {"name": "relativeRetentionPerformance"},
                        ],
                        "rows": [[0.05, 0.61, 0.40], [0.56, 0.50, 0.45]],
                    }
                )
            if kwargs.get("dimensions") == "insightTrafficSourceType":
                return _FakeReq(
                    {
                        "columnHeaders": [
                            {"name": "insightTrafficSourceType"},
                            {"name": "views"},
                            {"name": "estimatedMinutesWatched"},
                        ],
                        "rows": [["SHORTS", 55000 if "vidA" in filt else 350, 29000 if "vidA" in filt else 78]],
                    }
                )
            if "vidA" in filt:
                return _FakeReq(
                    {
                        "columnHeaders": [
                            {"name": "views"},
                            {"name": "estimatedMinutesWatched"},
                            {"name": "averageViewDuration"},
                            {"name": "averageViewPercentage"},
                            {"name": "subscribersGained"},
                            {"name": "subscribersLost"},
                            {"name": "likes"},
                            {"name": "comments"},
                            {"name": "shares"},
                        ],
                        "rows": [[56600, 29238, 57, 84.0, 56, 0, 658, 20, 13]],
                    }
                )
            return _FakeReq(
                {
                    "columnHeaders": [
                        {"name": "views"},
                        {"name": "estimatedMinutesWatched"},
                        {"name": "averageViewDuration"},
                        {"name": "averageViewPercentage"},
                        {"name": "subscribersGained"},
                        {"name": "subscribersLost"},
                        {"name": "likes"},
                        {"name": "comments"},
                        {"name": "shares"},
                    ],
                    "rows": [[357, 78, 35, 66.0, 0, 0, 7, 1, 0]],
                }
            )

        yta.reports.return_value.query.side_effect = fake_query
        client = analytics.YouTubeStudioClient(yt, yta)
        cmp = client.compare_videos("vidA", "vidB")
        self.assertEqual(cmp["deltas_a_minus_b"]["apv_pct"], 18.0)
        self.assertEqual(cmp["deltas_a_minus_b"]["hook_3s_pct"], 31.0)
        self.assertTrue(any("HOOK_GAP_0_3S" in f for f in cmp["diagnostic_flags"]))
        self.assertTrue(any("RETENTION_GAP" in f for f in cmp["diagnostic_flags"]))

    def test_oauth_readonly_scopes_and_mcp_server_registers_all_9_tools(self):
        self.assertEqual(
            auth.SCOPES,
            [
                "https://www.googleapis.com/auth/youtube.readonly",
                "https://www.googleapis.com/auth/yt-analytics.readonly",
            ],
        )
        tools = asyncio.run(server.mcp.list_tools())
        names = {t.name for t in tools}
        expected = {
            "yt_auth_status",
            "yt_channel_overview",
            "yt_list_videos",
            "yt_video_deep_dive",
            "yt_retention_curve",
            "yt_traffic_and_search",
            "yt_compare_videos",
            "yt_top_comments",
            "yt_parse_studio_csv",
        }
        self.assertEqual(names, expected)


if __name__ == "__main__":
    unittest.main()
