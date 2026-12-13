"""
Логіка бота без Telegram: сесії, імена файлів, запуск automix, прогрес, поділ на частини.
Окремий модуль, щоб його можна було перевірити без мережі й без бібліотеки Telegram.
"""
import asyncio
import collections
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
AUTOMIX = HERE / "automix.py"

AUDIO_EXTS = (".mp3", ".m4a", ".flac", ".wav", ".ogg", ".aac")
MIME_EXT = {
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a", "audio/aac": ".aac", "audio/flac": ".flac", "audio/x-flac": ".flac",
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/ogg": ".ogg", "audio/opus": ".ogg",
}


# ---------- імена файлів ----------

def safe_name(text: str, limit: int = 90) -> str:
    """Безпечне ім'я файлу: літери (також кирилиця), цифри, пробіл та кілька знаків; без ';' і '~'."""
    text = re.sub(r"[^\w\s.,()&'+\-]", "_", text or "", flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip(" ._")
    return text[:limit].strip(" ._") or "track"


def pick_ext(file_name: Optional[str], mime: Optional[str]) -> Optional[str]:
    ext = Path(file_name or "").suffix.lower()
    if ext in AUDIO_EXTS:
        return ext
    return MIME_EXT.get((mime or "").lower())


# ---------- сесія користувача ----------

@dataclass
class Track:
    path: Path
    label: str
    size: int
    order: int = 0            # message_id: зберігає порядок надсилання


@dataclass
class Session:
    root: Path
    tracks: list = field(default_factory=list)
    busy: bool = False
    keep_order: bool = False
    cancelled: bool = False
    _taken: set = field(default_factory=set)

    @property
    def tracks_dir(self) -> Path:
        return self.root / "tracks"

    def new_path(self, base: str, ext: str) -> Path:
        """Унікальний шлях для нового треку (резервується одразу, ще до завантаження)."""
        self.tracks_dir.mkdir(parents=True, exist_ok=True)
        name, n = safe_name(base), 1
        while f"{name}{ext}".lower() in self._taken or (self.tracks_dir / f"{name}{ext}").exists():
            n += 1
            name = f"{safe_name(base, 80)} ({n})"
        self._taken.add(f"{name}{ext}".lower())
        return self.tracks_dir / f"{name}{ext}"

    def release(self, path: Path) -> None:
        self._taken.discard(path.name.lower())

    def ordered(self) -> list:
        return sorted(self.tracks, key=lambda t: t.order)

    def reset(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        self.tracks.clear()
        self._taken.clear()
        self.busy = False
        self.keep_order = False
        self.cancelled = False


def prefix_for_order(session: Session) -> list:
    """Перейменовує файли у t01~..., t02~... за порядком надсилання. Повертає токени для --order."""
    tokens = []
    for i, tr in enumerate(session.ordered(), 1):
        new = tr.path.with_name(f"t{i:02d}~{tr.path.name}")
        os.replace(tr.path, new)
        tr.path = new
        tokens.append(f"t{i:02d}~")
    return tokens


def build_command(session: Session, out_path: Path, bitrate: str, max_tracks: int,
                  python: str = sys.executable) -> list:
    cmd = [python, "-u", str(AUTOMIX), str(session.tracks_dir), "--out", str(out_path),
           "--bars", "auto", "--bitrate", bitrate, "--max-tracks", str(max_tracks)]
    if session.keep_order:
        cmd += ["--order", ";".join(prefix_for_order(session))]
    return cmd


# ---------- прогрес ----------

_STAGES = [
    (re.compile(r"^Аналізую (\d+)/(\d+):"), "аналіз темпу й тональності", 0.00, 0.35),
    (re.compile(r"^Аналізую структуру бочки (\d+)/(\d+)"), "аналіз бочки", 0.35, 0.42),
    (re.compile(r"^Уточнюю сильну долю (\d+)/(\d+)"), "аналіз сильної долі", 0.42, 0.47),
    (re.compile(r"^Нейромережа визначає сильну долю (\d+)/(\d+)"), "нейромережа: сильна доля", 0.47, 0.65),
    (re.compile(r"^Змішую (\d+)/(\d+)"), "змішування", 0.65, 0.93),
]
_SIMPLE = [
    (re.compile(r"^Порядок міксу"), 0.65, "підбираю порядок треків"),
    (re.compile(r"^Вимірюю гучність"), 0.93, "вимірюю гучність"),
    (re.compile(r"^Мастеринг"), 0.95, "мастеринг"),
    (re.compile(r"^Готово"), 1.0, "готово"),
]


def parse_progress(line: str):
    """(частка 0..1, підпис етапу) або None."""
    for rx, label, lo, hi in _STAGES:
        m = rx.match(line)
        if m:
            i, n = int(m.group(1)), max(int(m.group(2)), 1)
            return lo + (hi - lo) * (i - 1) / n, f"{label} {i}/{n}"
    for rx, frac, label in _SIMPLE:
        if rx.match(line):
            return frac, label
    return None


# ---------- результат ----------

_LINE = re.compile(r"^(\d\d:\d\d:\d\d)\s+(\d+)\.\s+(.*?)\s+\|\s+([\d.]+) BPM\s+\|\s+(\w+)")


def clean_tracklist(txt: str):
    """(короткий треклист для повідомлення, повний текст без службових префіксів)."""
    full = re.sub(r"t\d\d~", "", txt)
    head = full.partition("\n--- діагностика ---")[0]
    lines = []
    for line in head.splitlines():
        m = _LINE.match(line)
        if m:
            lines.append(f"{m.group(1)}  {m.group(2)}. {m.group(3)}  ({m.group(4)} BPM, {m.group(5)})")
    return "\n".join(lines), full


def split_audio(ffmpeg: str, src: Path, out_dir: Path, max_mb: float, bitrate_kbps: int) -> list:
    """Ділить mp3 на частини не більші за max_mb без перекодування."""
    if src.stat().st_size <= max_mb * 1024 * 1024:
        return [src]
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = max(60, int(max_mb * 1024 * 1024 * 8 / (bitrate_kbps * 1000) * 0.96))
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-f", "segment", "-segment_time", str(seg),
           "-c", "copy", "-reset_timestamps", "1", str(out_dir / "part%02d.mp3")]
    r = subprocess.run(cmd, capture_output=True)
    parts = sorted(out_dir.glob("part*.mp3"))
    if r.returncode != 0 or not parts:
        raise RuntimeError("Не вдалося поділити мікс на частини:\n" + r.stderr.decode("utf-8", "ignore")[-500:])
    return parts


def bitrate_kbps(bitrate: str) -> int:
    m = re.match(r"(\d+)", bitrate)
    return int(m.group(1)) if m else 192


# ---------- запуск ----------

async def run_automix(cmd: list, on_line: Callable, timeout_s: float, register: Callable = None):
    """Запускає automix, віддає рядки виводу в on_line. Повертає (код, останні 40 рядків)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env)
    if register:
        register(proc)
    tail = collections.deque(maxlen=40)

    async def reader():
        async for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            tail.append(line)
            await on_line(line)

    try:
        await asyncio.wait_for(reader(), timeout=timeout_s)
        rc = await proc.wait()
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        rc = -999
    return rc, list(tail)


def ffmpeg_exe() -> str:
    exe = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


def free_disk_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def old_sessions(base: Path, max_age_h: float = 24.0) -> list:
    now = time.time()
    return [p for p in base.glob("*") if p.is_dir() and now - p.stat().st_mtime > max_age_h * 3600]
