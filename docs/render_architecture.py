"""Writes docs/architecture.svg, the README's animated architecture diagram.

    python3 docs/render_architecture.py

Standard library only. The picture is static SVG plus CSS keyframes (GitHub shows an SVG as an
image, so no script can run in it). One 20-second loop follows three paths in turn:

  blue    feed retrieval, ranking and ad selection
  teal    a click through Redpanda and Redis to the next request
  violet  the offline loop from the event log to a released model bundle.

Change the geometry or the timeline here and run the script again; do not edit the SVG.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

W, H = 1024, 548
LOOP_S = 20

BLUE, TEAL, VIOLET = "#0a7cff", "#0d9488", "#7c5cff"

style: list[str] = []
body: list[str] = []

_frames = 0


def window(start: float, end: float, fade: float = 0.6) -> str:
    """Keyframes for something that is visible from `start` to `end` (percent of the loop)."""
    global _frames
    _frames += 1
    name = f"w{_frames}"
    style.append(
        f"@keyframes {name} {{ 0%, {start:g}% {{ opacity: 0; }} {start + fade:g}%, {end:g}% {{ opacity: 1; }} "
        f"{end + fade:g}%, 100% {{ opacity: 0; }} }}"
    )
    return name


def comet(d: str, color: str, start: float, end: float) -> None:
    """A bright head with a soft tail that runs along path `d` between two points of the loop."""
    global _frames
    for cls, a, b in (("tail", 0.3, -1.0), ("head", 0.02, -1.28)):
        _frames += 1
        name = f"p{_frames}"
        style.append(
            f"@keyframes {name} {{ 0%, {start:g}% {{ opacity: 0; stroke-dashoffset: {a}; }} "
            f"{start + 0.01:g}% {{ opacity: 1; stroke-dashoffset: {a}; }} "
            f"{end:g}% {{ opacity: 1; stroke-dashoffset: {b}; }} "
            f"{end + 0.01:g}%, 100% {{ opacity: 0; stroke-dashoffset: {b}; }} }}"
        )
        body.append(
            f'<path d="{d}" pathLength="1" class="{cls}" stroke="{color}" style="animation-name:{name}"/>'
        )


def route(path: str, color: str, start: float, end: float, *, loop: bool = False) -> None:
    """Draw a permanent arrow and animate a pulse along the same path."""
    body.append(f'<path d="{path}" class="wire" marker-end="url(#arrow)"/>')
    if loop:
        body.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.5" opacity="0.45"/>'
        )
    comet(path, color, start, end)


def card(x: float, y: float, w: float, h: float, cls: str = "card") -> None:
    body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" class="{cls}"/>')


def ring(
    x: float, y: float, w: float, h: float, color: str, *spans: tuple[float, float], rx: int = 12
) -> None:
    for start, end in spans:
        body.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="ring" stroke="{color}" '
            f'style="animation-name:{window(start, end)}"/>'
        )


def text(x: float, y: float, s: str, cls: str, anchor: str = "start") -> None:
    a = "" if anchor == "start" else f' text-anchor="{anchor}"'
    body.append(f'<text x="{x}" y="{y}" class="{cls}"{a}>{escape(s)}</text>')


def titled(x: float, y: float, w: float, h: float, eyebrow: str, name: str, *subs: str) -> None:
    card(x, y, w, h)
    text(x + 12, y + 21, eyebrow, "eyebrow")
    text(x + 12, y + 42, name, "name")
    for i, line in enumerate(subs):
        text(x + 12, y + 61 + 16 * i, line, "sub")


def layer(y: int, number: str, title: str, sub: str, color: str, span: tuple[float, float]) -> None:
    body.append(f'<circle cx="27" cy="{y}" r="4" fill="{color}"/>')
    body.append(
        f'<circle cx="27" cy="{y}" r="7" class="ring" stroke="{color}" style="animation-name:{window(*span)}"/>'
    )
    text(40, y + 4, "LAYER " + number, "eyebrow")
    text(20, y + 30, title, "layer")
    text(20, y + 51, sub, "sub")


def return_label(x: int, label: str, payload: str, color: str, span: tuple[float, float]) -> None:
    """Keep the label legible as the pulse passes underneath it."""
    box = (x, 222, 158, 38)
    card(*box, cls="bg")
    ring(*box, color, span)
    body.append(f'<circle cx="{x + 13}" cy="234" r="4" fill="{color}"/>')
    text(x + 24, 238, label, "return")
    text(x + 24, 253, payload, "sub")


# Three horizontal layers. A request moves right, events and training data move left.
body.append(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="16" class="bg"/>')
layer(70, "01", "Online Serving", "Build the feed", BLUE, (0.5, 38.5))
layer(295, "02", "Real-time Feedback", "Update user state", TEAL, (39.5, 68.5))
layer(457, "03", "Offline Learning", "Train the next model", VIOLET, (69.5, 98.5))

for y in (221, 400):
    body.append(f'<path d="M22 {y}H172" class="divider"/>')

STORE = (220, 47, 152, 94)
SERVING = (410, 20, 306, 190)
FEED = (786, 47, 186, 94)

WORKER = (220, 272, 152, 94)
STATE = (410, 272, 270, 94)
STREAM = (786, 272, 186, 94)

DEPLOY = (220, 434, 152, 94)
BUNDLE = (407, 434, 132, 94)
TRAIN = (574, 434, 145, 94)
EVENT_LOG = (754, 434, 118, 94)
AD_LEDGER = (886, 434, 118, 94)

# Online serving
titled(*STORE, "NEXT.JS", "Storefront", "Shopper opens", "the home page")
card(*SERVING, cls="card strong")
text(424, 42, "Go API", "title")
text(702, 42, "100 ms budget", "sub", "end")
stages = [
    ("Retrieve", "SASRec · ItemCF · Popular", (4, 13)),
    ("Rank", "RRF · LightGBM or DCN-v2", (13, 23)),
    ("Ads", "GSP auction · Budget caps", (23, 32)),
]
for i, (name, detail, span) in enumerate(stages):
    y = 52 + 29 * i
    body.append(f'<rect x="422" y="{y}" width="282" height="25" rx="8" class="row"/>')
    body.append(
        f'<rect x="422" y="{y}" width="282" height="25" rx="8" class="rowon" style="animation-name:{window(*span)}"/>'
    )
    body.append(f'<circle cx="437" cy="{y + 12.5}" r="8" class="badge"/>')
    body.append(
        f'<circle cx="437" cy="{y + 12.5}" r="8" class="lit" fill="{BLUE}" style="animation-name:{window(span[0], 36)}"/>'
    )
    text(437, y + 16.5, str(i + 1), "badgenum", "middle")
    text(453, y + 17, name, "stage")
    text(521, y + 17, detail, "sub")
body.append('<path d="M424 147H702" class="divider"/>')
text(424, 171, "Python model server", "title")
text(702, 171, "gRPC", "sub", "end")
text(424, 192, "FAISS retrieval · ONNX inference", "sub")
titled(*FEED, "NEXT.JS", "Personalized feed", "Ranked products and", "sponsored slots")
ring(*STORE, BLUE, (0.5, 3))
route("M372 94H410", BLUE, 1, 4)
route("M716 94H786", BLUE, 32, 35)
ring(*FEED, BLUE, (34.5, 38.5))
ring(*FEED, TEAL, (39.5, 41.5))

# Real-time feedback
titled(*STREAM, "REDPANDA", "Event stream", "Impressions, clicks", "and purchases")
titled(
    *STATE,
    "REDIS",
    "Shopper history",
    "Clicks help find related products.",
    "Hide items seen in the last 24 hours.",
)
titled(*WORKER, "NEARLINE", "MiniOneRec", "Precompute extra", "candidates")
route("M879 141V272", TEAL, 40, 46)
text(868, 202, "Shopper events", "return", "end")
text(868, 219, "via the Go API", "sub", "end")
ring(*STREAM, TEAL, (45.5, 50))
route("M786 319H680", TEAL, 49, 53)
text(733, 309, "Aggregator", "edge", "middle")
ring(*STATE, TEAL, (52.5, 56.5), (64.5, 68))
route("M410 311H372", TEAL, 56, 59)
ring(*WORKER, TEAL, (58.5, 63))
route("M372 327H410", TEAL, 62, 65)
route(
    "M522 272V253Q522 241 534 241H730Q742 241 742 229V153Q742 141 730 141H716",
    TEAL,
    54,
    58,
    loop=True,
)
return_label(534, "Next request", "Updated user history", TEAL, (55, 58))
ring(*SERVING, TEAL, (57.5, 61))

# The log sink and billing consume independently. Only the event log feeds training.
route("M813 366V434", TEAL, 49, 53)
text(824, 404, "Log sink", "edge")
route("M945 366V434", TEAL, 49, 53)
text(934, 404, "Billing", "edge", "end")
titled(*AD_LEDGER, "POSTGRESQL", "Ad ledger", "One charge per", "eligible ad click")
ring(*AD_LEDGER, TEAL, (52.5, 56))

# Offline learning
titled(*EVENT_LOG, "POSTGRESQL", "Event log", "Impressions", "and clicks")
ring(*EVENT_LOG, TEAL, (52.5, 56))
titled(*TRAIN, "TRAINING", "Ad click model", "PySpark builds", "training samples")
titled(*BUNDLE, "VERSIONED", "Model bundle", "pCTR, rankers", "and FAISS index")
titled(*DEPLOY, "RELEASE", "Deploy model", "Validate bundle", "5% canary → 100%")
ring(*EVENT_LOG, VIOLET, (69.5, 72))
route("M754 481H719", VIOLET, 71, 74)
ring(*TRAIN, VIOLET, (73.5, 78))
route("M574 481H539", VIOLET, 77, 80)
ring(*BUNDLE, VIOLET, (79.5, 84))
route("M407 481H372", VIOLET, 83, 86)
ring(*DEPLOY, VIOLET, (85.5, 89))
route(
    "M220 481H208Q196 481 196 469V253Q196 241 208 241H443Q455 241 455 229V210",
    VIOLET,
    88,
    96,
    loop=True,
)
return_label(247, "Next release", "New model bundle", VIOLET, (93, 96))
ring(*SERVING, VIOLET, (95.5, 98.5))

DESC = (
    "Online serving. The Go API calls the Python model server over gRPC for FAISS retrieval and ONNX inference. "
    "Real-time feedback. The store sends shopper events to the Go API. Redpanda consumers update Redis "
    "for the next request and log events in PostgreSQL. Billing writes each eligible ad charge once to a separate ledger. "
    "MiniOneRec prepares additional candidates in the background. Offline learning. "
    "PySpark joins clicks to impressions to build training samples for the ad click model. "
    "The new model bundle returns to serving after validation and a 5% canary."
)

CSS = f"""
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Helvetica, Arial, "Liberation Sans", sans-serif; }}
    .eyebrow {{ font-size: 10.5px; font-weight: 600; letter-spacing: 0.08em; fill: #8e8e93; }}
    .title, .layer {{ font-size: 16px; font-weight: 650; fill: #1d1d1f; }}
    .name {{ font-size: 14.5px; font-weight: 600; fill: #1d1d1f; }}
    .stage {{ font-size: 12.5px; font-weight: 600; fill: #1d1d1f; }}
    .sub {{ font-size: 12px; fill: #6e6e73; }}
    .divider {{ stroke: #e5e5ea; stroke-width: 1; }}
    .return {{ font-size: 12px; font-weight: 600; fill: #48484a; }}
    .edge {{ font-size: 11.5px; fill: #6e6e73; }}
    .badgenum {{ font-size: 11px; font-weight: 700; fill: #ffffff; }}

    .bg {{ fill: #fbfbfd; stroke: #e5e5ea; }}
    .card {{ fill: #ffffff; stroke: #e5e5ea; stroke-width: 1; }}
    .strong {{ stroke: #d1d1d6; }}
    .row {{ fill: #f5f5f7; }}
    .rowon {{ fill: #e8f0ff; stroke: {BLUE}; stroke-width: 1.5; opacity: 0; animation: {LOOP_S}s linear infinite; }}
    .badge {{ fill: #c7c7cc; }}
    .lit {{ opacity: 0; animation: {LOOP_S}s linear infinite; }}
    .ring {{ fill: none; stroke-width: 2; opacity: 0; animation: {LOOP_S}s linear infinite; }}
    .wire {{ fill: none; stroke: #98989f; stroke-width: 1.7; }}

    /* A comet: a soft tail with a bright head. */
    .tail, .head {{ fill: none; stroke-linecap: round; opacity: 0; animation: {LOOP_S}s linear infinite; }}
    .tail {{ stroke-width: 3; stroke-opacity: 0.35; stroke-dasharray: 0.3 3; stroke-dashoffset: 0.3; }}
    .head {{ stroke-width: 5; stroke-dasharray: 0.02 3; stroke-dashoffset: 0.02; }}
    @media (prefers-reduced-motion: reduce) {{
      .tail, .head, .ring, .lit, .rowon {{ animation: none; }}
    }}
"""

svg = "\n".join(
    [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        'lang="en" aria-labelledby="title desc">',
        '  <title id="title">RecLoop system architecture</title>',
        f'  <desc id="desc">{escape(DESC)}</desc>',
        "  <style>" + CSS + "    " + "\n    ".join(style) + "\n  </style>",
        '  <defs><marker id="arrow" viewBox="0 0 6 6" markerWidth="8" markerHeight="8" refX="5" refY="3" '
        'orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L6 3 L0 6 z" fill="#818189"/></marker></defs>',
        *("  " + line for line in body),
        "</svg>",
        "",
    ]
)
out = Path(__file__).with_name("architecture.svg")
out.write_text(svg, encoding="utf-8")
print(f"{out} ({out.stat().st_size:,} bytes)")
