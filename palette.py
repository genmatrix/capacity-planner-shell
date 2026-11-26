"""House identity and colour palette — the part of the brand that is NOT
Streamlit (split out of brand.py on 2026-11-25).

Shared by both front ends: brand.py (Streamlit CSS, HTML components, the
Altair theme) re-exports everything here, and the desktop editor imports this
module directly. So nothing in this file may import streamlit or altair.

The publish pipeline's wordmark rewrite matches the DEFAULT_MARK /
DEFAULT_WORD lines below by exact text, in whichever allowlisted file holds
them — they must stay string literals.
"""
import json
import os

import collab

# ---------------------------------------------------------------- identity
# The wordmark is a LOCAL setting, not part of the code.
#
# Why it works this way: the production copy has to carry the real organisation's
# name, and nothing carrying that name may ever reach the public shell. So the
# name lives in a file that is NOT in the distribution — not in publish
# ALLOWLIST, not in git — and the code ships only these generic defaults. Three
# consequences worth knowing:
#
#   * Re-extracting a shell ZIP over the app folder does NOT clobber it. A ZIP
#     adds and overwrites what it contains; branding.json is not in it, so a
#     production-side update keeps the organisation's branding without re-entering.
#   * It sits beside the app, so on the share every planner sees the same
#     wordmark — same pattern as data_paths.json and holidays.json.
#   * DEFAULT_MARK and DEFAULT_WORD must stay STRING LITERALS. The publish
#     pipeline rewrites them by exact text match ("WFM" -> "WFM"), and the
#     banned-term scan rejects the untransformed value — so computing them, or
#     moving them into the JSON file as the source of truth, would silently
#     take the scrubbing off the public build.
IDENTITY_FILE = collab.TEAM_DIR / "branding.json"   # team config (see collab.TEAM_DIR)
DEFAULT_MARK = "WFM"
DEFAULT_WORD = "WFM"
DEFAULT_SUB = "Workforce Management"


# identity() is called several times per rerun (masthead, footer, page title)
# and the file lives on the share, where every open is 2-3 network round
# trips. Cache the parse per process, revalidated by ONE os.stat — the file
# is written atomically (temp + replace), so a change always moves
# (mtime_ns, size). A missing file caches as "defaults" against sig None.
_IDENT_CACHE: dict = {"sig": (), "data": {}}


def identity() -> dict:
    """{mark, word, sub} — the local override if there is one, else the
    shipped defaults. Never raises: a missing, unreadable or half-written file
    just means defaults, because a branding file is not worth a broken app."""
    try:
        stt = os.stat(IDENTITY_FILE)
        sig = (stt.st_mtime_ns, stt.st_size)
    except OSError:
        sig = None
    if _IDENT_CACHE["sig"] == sig:
        data = _IDENT_CACHE["data"]
    else:
        data = {}
        if sig is not None:
            try:
                data = json.loads(IDENTITY_FILE.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except (OSError, ValueError):
                pass
        _IDENT_CACHE["sig"] = sig
        _IDENT_CACHE["data"] = data

    def pick(key, default, limit):
        v = data.get(key)
        v = v.strip() if isinstance(v, str) else ""
        return (v or default)[:limit]

    return {"mark": pick("mark", DEFAULT_MARK, 4),
            "word": pick("word", DEFAULT_WORD, 40),
            "sub": pick("sub", DEFAULT_SUB, 60)}


def save_identity(mark: str, word: str, sub: str) -> None:
    """Write the override beside the app, atomically (temp + replace) so a
    planner never reads a half-written file off the share."""
    payload = {"mark": (mark or "").strip()[:4],
               "word": (word or "").strip()[:40],
               "sub": (sub or "").strip()[:60]}
    tmp = IDENTITY_FILE.with_suffix(f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, IDENTITY_FILE)


def reset_identity() -> None:
    """Back to the shipped defaults — the state the public shell must be in."""
    try:
        IDENTITY_FILE.unlink()
    except OSError:
        pass

# ---------------------------------------------------------------- palette
# "Member Hall" — the light palette, taken from the org's live public-site
# stylesheet rather than from a screenshot, so each value keeps the job it does
# there: RED is the masthead and nothing else, TEAL is every link and action,
# deep navy is body copy, warm grays are the ground.
#
# (Deliberately no vendor/company name in this file — it ships to the PUBLIC
# shell repo, whose publish gate rejects identifying terms. See the note in
# scripts/publish_github.py.)
#
# Two values look like typos and are not:
#   * SUPPLY is #0089a0, not the site's own #007c89. The site value sits just
#     under the chroma floor and reads gray as a chart fill; TEAL keeps the true
#     site value for UI chrome, where it is text and borders, not a data mark.
#   * COVERED/TIGHT/SHORT are RESERVED status colors. Never reuse one as a
#     series color — CATEGORICAL below deliberately avoids their hues.
BG = "#f4f5f5"            # page ground
SURFACE = "#ffffff"       # cards — solid; glass belongs to a dark ground
BORDER = "#d5d7d9"
BORDER_SOFT = "#e6e8e9"
TEXT = "#192838"          # headings / primary ink
BODY = "#4d5f69"          # secondary ink
MUTED = "#5f6d76"         # captions, axis labels. Darker than the source
                          # site's caption gray, which lands at 3.4:1 on this
                          # ground — too low for 11px labels. This clears 4.5:1
                          # on both the white card and the page gray.

RED = "#d12a2e"           # masthead ONLY — never a data color
TEAL = "#007c89"          # links, actions, the through-line
TEAL_DK = "#00636e"

# data marks
DEMAND = "#3b4fc8"        # Required FTE
SUPPLY = "#0089a0"        # Staffed FTE

# reserved status colors
COVERED = "#0f7f55"
TIGHT = "#b5730f"
SHORT = "#ab111a"
NEUTRAL = "#e9ebec"       # diverging-scale midpoint

# tints — pill and chip backgrounds on white
COVERED_BG = "#e8f1ed"
TIGHT_BG = "#f8f1e2"
SHORT_BG = "#f9e9ea"
TEAL_BG = "#e4f0f2"

# Series hues that are NOT status colors — named so the categorical range and
# the LOB accents share one definition instead of repeating hex literals.
RUST = "#b44f00"
INDIGO = "#4158bd"
PLUM = "#a72e5a"

# Scenario compare shows at most 4 series. Validated against the white card
# surface: worst adjacent CVD ΔE 16.6, normal-vision ΔE 23.2, all ≥ 3:1.
# Six well-separated hues are not achievable while also reserving red, amber
# and green — which is why this is four, not six.
CATEGORICAL = [SUPPLY, RUST, INDIGO, PLUM]

# Legacy names, kept as aliases so the existing call sites in
# capacity_planner.py keep working unchanged. Prefer the semantic names above
# in new code; these can be retired in a follow-up pass.
CYAN = SUPPLY
VIOLET = DEMAND
GREEN = COVERED
AMBER = TIGHT
AMBER_LT = "#8f5a0c"      # darker than AMBER: this one lands on white as text
PINK = SHORT

# Per-item accent gradients — assigned to LOBs cyclically.
ACCENTS = [
    (TEAL, DEMAND),
    (DEMAND, INDIGO),
    (COVERED, SUPPLY),
    (TIGHT, RUST),
]


def accent_for(i: int) -> tuple[str, str]:
    return ACCENTS[i % len(ACCENTS)]
