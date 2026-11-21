"""Find the viral moments in a long stream VOD without downloading all of it.

`scout` reads the audience signals that a platform already has for a VOD:

  * YouTube "Most replayed" heatmap (yt-dlp `heatmap`): where viewers rewound
    and rewatched. Free, instant, and the strongest signal there is.
  * Chat replay (optional, `--chat`): messages per 10 s compared with the
    5 minutes around them, with extra weight for reaction messages
    ("LMAO", "💀", "W", "CLIP IT", "???", all caps). YouTube chat comes from
    yt-dlp's live_chat replay; Twitch chat needs `pip install chat-downloader`.
  * A Twitch/Kick clips page (e.g. twitch.tv/xqc/clips?range=7d): clips viewers
    already made, ranked by views. Each clip is used as is.

It ranks windows by those signals, downloads only the top windows (a few
minutes each, not the 8-hour VOD) and runs `prepare` on each one, so each
window gets a transcript and frames for the picker. Layout:

  <work>/scout.json      every signal bin + the ranked candidate windows
  <work>/w01/            a normal work dir (source, transcript, frames)
  <work>/w01/highlights.json   written by the picker, as usual
"""
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BIN = 10.0  # seconds per signal bin

# Messages that mean "something just happened" in stream chat.
_REACTION = re.compile(
    r"(lmao|lmfao|lol+|haha+|omg|wtf|bro+|nah+|no way|clip|w+\b|l+\b|\?\?+|!!+|"
    r"kekw|omegalul|lul+|pog|poggers|monkas|icant|sadge|"
    r"💀|😂|🤣|😭|🔥|😱|😳|‼️|❗)",
    re.IGNORECASE,
)


def _fmt(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _ytdlp():
    from .downloader import _import_ytdlp
    return _import_ytdlp()


def fetch_info(url: str) -> Dict:
    yt_dlp = _ytdlp()
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "extract_flat": "in_playlist"}
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.sanitize_info(ydl.extract_info(url, download=False))


# ---------------------------------------------------------------- signals ----

def heatmap_bins(info: Dict, n_bins: int) -> List[float]:
    """YouTube 'Most replayed' values (0..1) spread onto BIN-second bins."""
    bins = [0.0] * n_bins
    for m in info.get("heatmap") or []:
        s, e, v = float(m["start_time"]), float(m["end_time"]), float(m["value"])
        for b in range(int(s // BIN), min(n_bins, int(math.ceil(e / BIN)))):
            bins[b] = max(bins[b], v)
    return bins


def _chat_youtube(url: str, work: Path) -> List[Tuple[float, str]]:
    yt_dlp = _ytdlp()
    opts = {
        "quiet": True, "no_warnings": True, "skip_download": True,
        "writesubtitles": True, "subtitleslangs": ["live_chat"],
        "outtmpl": str(work / "chat.%(ext)s"),
    }
    print("[scout] downloading YouTube chat replay (big streams can take a while)...", flush=True)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    path = next(iter(work.glob("chat*.live_chat.json")), None)
    if not path:
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            act = d.get("replayChatItemAction") or {}
            t = float(act.get("videoOffsetTimeMsec", 0)) / 1000.0
            for a in act.get("actions", []):
                item = (a.get("addChatItemAction") or {}).get("item") or {}
                r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                if not r:
                    continue
                runs = (r.get("message") or {}).get("runs", [])
                text = "".join(x.get("text") or (x.get("emoji") or {}).get("shortcuts", [""])[0] for x in runs)
                out.append((t, text))
    return out


def _chat_downloader(url: str) -> List[Tuple[float, str]]:
    try:
        from chat_downloader import ChatDownloader  # type: ignore
    except ImportError:
        print("[scout] Twitch chat needs: pip install chat-downloader (skipping chat)", flush=True)
        return []
    print("[scout] downloading chat replay with chat-downloader...", flush=True)
    out = []
    for m in ChatDownloader().get_chat(url):
        t = m.get("time_in_seconds")
        if t is not None:
            out.append((float(t), m.get("message") or ""))
    return out


def fetch_chat(url: str, info: Dict, work: Path) -> List[Tuple[float, str]]:
    try:
        if "live_chat" in (info.get("subtitles") or {}):
            return _chat_youtube(url, work)
        return _chat_downloader(url)
    except Exception as e:  # chat is a bonus signal; never fail the scout on it
        print(f"[scout] chat replay failed ({e}); continuing without chat", flush=True)
        return []


def _is_reaction(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    shouting = len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) > 0.8
    return shouting or bool(_REACTION.search(text))


def chat_bins(chat: List[Tuple[float, str]], n_bins: int) -> Tuple[List[float], List[float]]:
    """(spike score per bin, raw weighted message count per bin)."""
    raw = [0.0] * n_bins
    for t, text in chat:
        b = int(t // BIN)
        if 0 <= b < n_bins:
            raw[b] += 2.0 if _is_reaction(text) else 1.0
    spike = [0.0] * n_bins
    half = int(150 // BIN)  # 5-minute baseline around each bin
    for b in range(n_bins):
        around = raw[max(0, b - half): b + half + 1]
        base = statistics.median(around) if around else 0.0
        spike[b] = raw[b] / (base + 3.0)  # +3 keeps quiet stretches from looking like spikes
    return spike, raw


def _normalize(xs: List[float]) -> List[float]:
    top = max(xs) if xs else 0.0
    return [x / top for x in xs] if top > 0 else xs


def _smooth(xs: List[float], k: int = 1) -> List[float]:
    return [max(xs[max(0, i - k): i + k + 1]) for i in range(len(xs))]


def rank_windows(
    score: List[float], top: int, before: float, after: float, duration: float,
    skip_start: float = 0.0,
) -> List[Dict]:
    """Greedy peak picking with no overlapping windows."""
    order = sorted(range(len(score)), key=lambda b: score[b], reverse=True)
    picked: List[Dict] = []
    for b in order:
        if len(picked) >= top or score[b] <= 0:
            break
        peak = b * BIN + BIN / 2
        if peak < skip_start:
            continue
        s, e = max(0.0, peak - before), min(duration, peak + after)
        if any(s < p["end"] and e > p["start"] for p in picked):
            continue
        picked.append({"peak": peak, "start": s, "end": e, "score": round(score[b], 3)})
    return picked


# ------------------------------------------------------------- download ------

def download_window(url: str, start: float, end: float, out_base: Path, height: int = 1080) -> str:
    yt_dlp = _ytdlp()
    from yt_dlp.utils import download_range_func  # type: ignore
    opts = {
        "quiet": True, "no_warnings": True, "noprogress": True,
        "format": f"bestvideo[height<={height}]+bestaudio/best[height<={height}]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(out_base) + ".%(ext)s",
        "download_ranges": download_range_func(None, [(start, end)]),
        "force_keyframes_at_cuts": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    for ext in (".mp4", ".mkv", ".webm"):
        if os.path.exists(str(out_base) + ext):
            return str(out_base) + ext
    raise RuntimeError(f"download of {_fmt(start)}-{_fmt(end)} produced no file")


def _download_whole(url: str, out_base: Path, height: int = 1080) -> str:
    yt_dlp = _ytdlp()
    opts = {
        "quiet": True, "no_warnings": True, "noprogress": True,
        "format": f"bestvideo[height<={height}]+bestaudio/best[height<={height}]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(out_base) + ".%(ext)s",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    for ext in (".mp4", ".mkv", ".webm"):
        if os.path.exists(str(out_base) + ext):
            return str(out_base) + ext
    raise RuntimeError(f"download of {url} produced no file")


# ----------------------------------------------------------------- scout -----

def scout(
    url: str,
    work: Optional[Path] = None,
    top: int = 8,
    before: float = 75.0,
    after: float = 45.0,
    use_chat: bool = False,
    download: bool = True,
    language: Optional[str] = "en",
    skip_start: float = 120.0,
) -> Path:
    from .workflow import _write_json, prepare

    info = fetch_info(url)
    vid = info.get("id") or "stream"
    work = Path(work) if work else Path("work") / re.sub(r"[^A-Za-z0-9_-]+", "_", vid)
    work.mkdir(parents=True, exist_ok=True)

    entries = info.get("entries")
    if entries:  # a clips page: viewers already cut the moments
        clips = sorted(
            (e for e in entries if e), key=lambda e: e.get("view_count") or 0, reverse=True,
        )[:top]
        cands = [{
            "id": f"w{i:02d}", "url": c.get("url") or c.get("webpage_url"),
            "title": c.get("title"), "views": c.get("view_count"), "duration": c.get("duration"),
        } for i, c in enumerate(clips, 1)]
        _write_json(work / "scout.json", {"source": url, "kind": "clips", "candidates": cands})
        for c in cands:
            print(f"[scout] {c['id']}  {c.get('views') or 0:>9,} views  {c['title']}", flush=True)
        if download:
            for c in cands:
                d = work / c["id"]
                d.mkdir(exist_ok=True)
                prepare(_download_whole(c["url"], d / "source"), d, language)
        return work

    duration = float(info.get("duration") or 0)
    if duration <= 0:
        raise RuntimeError("couldn't read the video's duration (is it still live?)")
    n_bins = int(math.ceil(duration / BIN))

    heat = heatmap_bins(info, n_bins)
    chat = fetch_chat(url, info, work) if use_chat else []
    spike, raw = chat_bins(chat, n_bins) if chat else ([0.0] * n_bins, [0.0] * n_bins)
    if not any(heat) and not chat:
        raise RuntimeError(
            "no audience signal: this video has no 'Most replayed' data yet. "
            "Re-run with --chat, or use the streamer's clips page instead."
        )

    h_n, c_n = _normalize(heat), _normalize(_smooth(spike))
    w_h, w_c = (0.6, 0.4) if (any(heat) and chat) else ((1.0, 0.0) if any(heat) else (0.0, 1.0))
    score = [w_h * a + w_c * b for a, b in zip(h_n, c_n)]
    # A chat spike lags the moment by ~10-20s, so the window reaches further back.
    cands = rank_windows(score, top, before, after, duration, skip_start)

    by_bin: Dict[int, List[str]] = {}
    for t, text in chat:
        by_bin.setdefault(int(t // BIN), []).append(text)
    for i, c in enumerate(cands, 1):
        c["id"] = f"w{i:02d}"
        c["heat"] = round(heat[int(c["peak"] // BIN)], 3)
        c["chat_per_10s"] = raw[int(c["peak"] // BIN)]
        b0 = int(c["peak"] // BIN)
        c["chat_sample"] = [m for b in range(b0 - 1, b0 + 3) for m in by_bin.get(b, [])][:40]
        print(
            f"[scout] {c['id']}  peak {_fmt(c['peak'])}  window {_fmt(c['start'])}-{_fmt(c['end'])}"
            f"  score {c['score']:.2f}  replay {c['heat']:.2f}  chat {c['chat_per_10s']:.0f}/10s",
            flush=True,
        )

    _write_json(work / "scout.json", {
        "source": url, "kind": "vod", "id": vid, "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"), "duration": duration,
        "views": info.get("view_count"), "bin_seconds": BIN, "chat_messages": len(chat),
        "heatmap": heat, "chat_spike": [round(x, 3) for x in spike], "candidates": cands,
    })

    if download:
        for c in cands:
            d = work / c["id"]
            d.mkdir(exist_ok=True)
            print(f"[scout] downloading {c['id']} {_fmt(c['start'])}-{_fmt(c['end'])}", flush=True)
            src = download_window(url, c["start"], c["end"], d / "source")
            prepare(src, d, language)
            meta = json.loads((d / "source.json").read_text())
            meta.update({"vod": url, "vod_offset": c["start"]})
            _write_json(d / "source.json", meta)
    print(f"[scout] done -> {work}. Pick clips in each {work}/wNN/highlights.json", flush=True)
    return work
