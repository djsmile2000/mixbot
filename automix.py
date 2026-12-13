"""
Автомікс house-треків (extended-версії) з папки в один файл.

Що робить:
  1) аналізує кожен трек: BPM, сітку тактів, тональність (код Camelot)
  2) підбирає порядок: BPM зростає, сусідні треки по можливості гармонійні
  3) змішує: вирівнювання темпу (плавний підйом), кросфейд на 16 тактів,
     обмін басами посередині переходу, фрази по 8 тактів

Встановлення (один раз):
    py -3.12 -m pip install librosa scipy numpy imageio-ffmpeg

Використання:
    py -3.12 automix.py "C:\\шлях\\до\\папки" --analyze-only   (лише порядок, без мікса)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --out mix.mp3
    py -3.12 automix.py "C:\\шлях\\до\\папки" --bars 32        (довші переходи)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --shift "Lenaa=2" --shift "Alex=1"   (ручний зсув сильної долі)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --downbeat auto   (зсув за евристикою)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --downbeat model  (сильна доля лише за нейромережею beat_this)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --bars auto      (довжина переходу за схожістю бочки/басу)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --order "Losev;Grooba;Lenaa"   (ручний порядок)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --tempo 123   (усі треки на одному темпі)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --align-pair "Puncher>Eyes"   (підгонка бочок лише в цьому переході)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --delay "Puncher>Eyes=120"    (ручна затримка B у переході, мс)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --gain 1.0      (за замовчуванням: лише +1.0 dB, без лімітера)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --master peak   (підсилення до піків -1.1 dBTP)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --master limit --lufs -12.5   (гучніше з легким лімітером)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --check     (фрагменти з клацаннями для перевірки сітки)
    py -3.12 automix.py "C:\\шлях\\до\\папки" --nudge "Quest=-20" --bpm-set "Maru=123.5"

Результат: mix.mp3 і mix.mp3.txt (треклист з таймкодами у міксі).
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

SR = 44100            # частота дискретизації міксу
AN_SR = 22050         # частота для аналізу
LEAD = int(0.12 * SR)      # запас аудіо з боків шматка (краї atempo неточні)
XF = int(0.004 * SR)       # склейка шматків, 4 мс
BITRATE = ["320k"]           # бітрейт mp3 на виході (--bitrate)
DELTA = [0.020]            # на скільки atempo випереджає вміст, с (уточнюється калібруванням)
EXTS = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg")

# ваги підбору порядку
KEY_W, DEC_W, JUMP_W, TOL, MAX_JUMP = 10.0, 50.0, 1.5, 1.0, 8.0

MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CAM_MAJ = [8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1]   # C, Db, D, Eb, E, F, F#, G, Ab, A, Bb, B
CAM_MIN = [5, 12, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10]   # Cm, C#m, Dm, D#m, Em, Fm, F#m, Gm, G#m, Am, A#m, Bm


DIAG: list = []


def say(msg: str) -> None:
    """Друкує повідомлення й зберігає його для файлу з треклистом (діагностика)."""
    print(msg)
    DIAG.append(msg)


def ff() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def fmt(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def decode(path: str, sr: int, channels: int) -> np.ndarray:
    cmd = [ff(), "-nostdin", "-i", path, "-f", "f32le", "-ac", str(channels),
           "-ar", str(sr), "-loglevel", "error", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", errors="ignore"))
    a = np.frombuffer(r.stdout, dtype=np.float32)
    return a.reshape(-1, 2) if channels == 2 else a


# ---------- аналіз ----------

def detect_key(y: np.ndarray, sr: int) -> str:
    import librosa
    mid = len(y) // 2
    seg = y[max(0, mid - 60 * sr): mid + 60 * sr]
    chroma = librosa.feature.chroma_stft(y=seg, sr=sr).mean(axis=1)
    best = None
    for pc in range(12):
        rolled = np.roll(chroma, -pc)
        for prof, table, letter in ((MAJ, CAM_MAJ, "B"), (MIN, CAM_MIN, "A")):
            c = np.corrcoef(rolled, prof)[0, 1]
            if best is None or c > best[0]:
                best = (c, table[pc], letter)
    return f"{best[1]}{best[2]}"


def refine_grid(env: np.ndarray, fps: float, bpm0: float, span: float = 0.04):
    """Точний BPM і фаза сітки: перебір кандидатів по огинаючій onset.
    librosa дає темп лише з кроком близько 2-3%, цього замало для бітматчингу."""
    n = len(env)
    x = np.arange(n)

    def search(cands, phase_step):
        best = (-1.0, bpm0, 0.0)
        for bpm in cands:
            P = fps * 60.0 / bpm
            k = np.arange(int((n - 1 - P) / P))
            if len(k) < 16:
                continue
            ph = np.arange(0.0, P, phase_step)[:, None]
            score = np.interp(ph + k[None, :] * P, x, env).mean(axis=1)
            j = int(score.argmax())
            if score[j] > best[0]:
                best = (float(score[j]), float(bpm), float(ph[j, 0]))
        return best

    _, b1, _ = search(np.arange(bpm0 * (1 - span), bpm0 * (1 + span), 0.05), 1.0)
    _, b2, ph = search(np.arange(b1 - 0.1, b1 + 0.1, 0.005), 0.25)
    return b2, ph / fps


def analyze(path: str, lo: float, hi: float) -> dict:
    import librosa
    from scipy.ndimage import gaussian_filter1d
    y = decode(path, AN_SR, 1)
    yt, (s, e) = librosa.effects.trim(y, top_db=45)
    tempo, _ = librosa.beat.beat_track(y=yt, sr=AN_SR, start_bpm=124)
    bpm0 = float(np.atleast_1d(tempo)[0])
    while bpm0 < lo:
        bpm0 *= 2
    while bpm0 >= hi:
        bpm0 /= 2
    hop = 128
    env = librosa.onset.onset_strength(y=yt, sr=AN_SR, hop_length=hop)
    env = gaussian_filter1d(env.astype(np.float64), 1.0)
    bpm, g0 = refine_grid(env, AN_SR / hop, bpm0)
    p = 60.0 / bpm
    dur = len(yt) / AN_SR
    t = {
        "path": path, "name": os.path.splitext(os.path.basename(path))[0],
        "bpm": float(bpm), "p": float(p), "g0": float(g0),
        "n_bars": int((dur - g0) / (4 * p)), "key": detect_key(yt, AN_SR),
        "start": s / AN_SR, "end": e / AN_SR,
    }
    return t


def downbeat_phase(feat: np.ndarray, fps: float, g0: float, p: float):
    """Який із 4 бітів сітки є початком такту. На межі такту найчастіше змінюється
    спектр (входять і виходять елементи), тож шукаємо біт зі стабільно найбільшою зміною.
    Повертає (зсув 0..3 біти, впевненість; ~1.0 означає, що чіткої переваги немає)."""
    n = int((feat.shape[1] / fps - g0) / p) - 1
    if n < 32:
        return 0, 0.0
    a = np.clip(np.round((g0 + p * np.arange(n + 1)) * fps).astype(int), 0, feat.shape[1] - 1)
    C = np.concatenate([np.zeros((feat.shape[0], 1)), np.cumsum(feat, axis=1)], axis=1)
    M = ((C[:, a[1:]] - C[:, a[:-1]]) / np.maximum(a[1:] - a[:-1], 1)).T
    nov = np.abs(np.diff(M, axis=0)).sum(axis=1)        # nov[j]: зміна на біті j+1
    idx = np.arange(1, n)
    score = np.array([nov[idx % 4 == ph].mean() for ph in range(4)])
    ph = int(score.argmax())
    return ph, float(score[ph] / (score.mean() + 1e-9))


def add_downbeat(t: dict) -> None:
    import librosa
    y = decode(t["path"], AN_SR, 1)
    y = y[int(t["start"] * AN_SR): int(t["end"] * AN_SR)]
    mel = librosa.power_to_db(librosa.feature.melspectrogram(
        y=y, sr=AN_SR, n_fft=2048, hop_length=512, n_mels=40))
    t["phi"], t["conf"] = downbeat_phase(mel, AN_SR / 512, t["g0"], t["p"])


_MODEL = {}


def phase_from_downbeats(downbeats, start: float, g0: float, p: float):
    """Який біт сітки є початком такту, за списком сильних долей від моделі.
    Повертає (зсув 0..3 біти, частка тактів, що підтверджують цей зсув)."""
    d = np.asarray(downbeats, dtype=float) - start - g0
    d = d[d > -0.5 * p]
    if len(d) < 8:
        return 0, 0.0
    k = np.round(d / p).astype(int)
    k = k[np.abs(d / p - k) < 0.25]              # лише удари, що лягають на сітку
    if len(k) < 8:
        return 0, 0.0
    counts = np.bincount(k % 4, minlength=4)
    ph = int(counts.argmax())
    return ph, float(counts[ph] / counts.sum())


def add_downbeat_model(t: dict, required: bool = True) -> None:
    if _MODEL.get("missing"):
        return
    try:
        from beat_this.inference import File2Beats
    except ImportError:
        if not required:
            _MODEL["missing"] = True
            say("  Нейромережа beat_this не встановлена: сильну долю обираю без неї (початок файлу + вхід бочки).")
            return
        sys.exit("Для режиму --downbeat model встанови бібліотеку:\n"
                 "  py -3.12 -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu\n"
                 "  py -3.12 -m pip install https://github.com/CPJKU/beat_this/archive/main.zip")
    if "f2b" not in _MODEL:
        print("Завантажую модель beat_this (перший раз докачає файли)...")
        _MODEL["f2b"] = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    _, downbeats = _MODEL["f2b"](t["path"])
    t["md"] = [round(float(x), 3) for x in downbeats]
    t["phi_m"], t["conf_m"] = phase_from_downbeats(downbeats, t["start"], t["g0"], t["p"])


def kick_structure(y: np.ndarray, sr: int, g0: float, p: float) -> dict:
    """Де бочка заходить і закінчується, її «підпис» (спектр, спад) і де починається удар.
    Усі часи в секундах від початку обрізаного треку."""
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d
    env, fs = kick_env_ex(y, sr)
    n = int((len(y) / sr - g0) / p) - 1
    if n < 32:
        return {}
    idx = np.clip(np.round((g0 + p * np.arange(n)) * fs).astype(int), 0, len(env) - 1)
    w = max(int(0.04 * fs), 1)
    strength = maximum_filter1d(env, size=2 * w + 1)[idx]
    ref = float(np.percentile(strength, 90)) + 1e-12
    present = strength >= 0.4 * ref
    c = np.convolve(present.astype(float), np.ones(16), mode="valid")   # 16 бітів поспіль, бочка у 14+
    good = np.where(c >= 14)[0]
    if len(good) == 0:
        return {}
    w0, w1 = int(good[0]), int(good[-1])
    k_first = next(j for j in range(w0, w0 + 16) if present[j])        # справжній перший удар вікна
    k_last = max(j for j in range(w1, w1 + 16) if present[j])
    res = {"t_first": g0 + k_first * p, "t_last": g0 + k_last * p}
    lo = sosfiltfilt(butter(4, 300, "low", fs=sr, output="sos"), y)
    beats = sorted((j for j in range(k_first, k_last + 1) if present[j]), key=lambda j: -strength[j])[:150]
    pre, post = int(0.03 * sr), int(0.25 * sr)
    acc, cnt = np.zeros(pre + post), 0
    for j in beats:
        q = int(round((g0 + j * p) * sr))
        if q - pre >= 0 and q + post <= len(lo):
            acc += lo[q - pre: q + post]
            cnt += 1
    if cnt < 8:
        return res
    tm = acc / cnt                                            # когерентне середнє бочки
    e = gaussian_filter1d(np.abs(tm), 0.002 * sr)
    pk = int(np.argmax(e))
    on = int(np.argmax(e >= 0.15 * e[pk]))                    # початок удару: 15% від піку
    after = np.where(e[pk:] <= 0.25 * e[pk])[0]
    seg = tm[on: on + int(0.2 * sr)]
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 4096)) ** 2
    fr = np.fft.rfftfreq(4096, 1 / sr)
    edges = [30, 40, 52, 66, 82, 100, 125, 155, 195, 250]
    res.update(onset_ms=(on - pre) / sr * 1000.0,
               decay_ms=float(after[0] / sr * 1000.0) if len(after) else 250.0,
               spec=[float(np.log10(sp[(fr >= f0) & (fr < f1)].sum() + 1e-12))
                     for f0, f1 in zip(edges[:-1], edges[1:])])
    return res


def add_kick_structure(t: dict) -> None:
    y = decode(t["path"], AN_SR, 1)
    y = y[int(t["start"] * AN_SR): int(t["end"] * AN_SR)]
    t["ks"] = kick_structure(y, AN_SR, t["g0"], t["p"])


def kick_bars(t: dict):
    """(перший, останній такт із бочкою) відносно поточної сітки або None."""
    ks = t.get("ks") or {}
    if ks.get("t_first") is None:
        return None
    bar = 4 * t["p"]
    return (max(0, int(math.ceil((ks["t_first"] - t["g0"]) / bar - 0.25))),
            int(math.floor((ks["t_last"] - t["g0"]) / bar + 0.05)))


def kick_similarity(a: dict, b: dict):
    """Схожість бочки й басу двох треків, 0..1 (форма спектра 30-250 Гц і швидкість спаду)."""
    sa, sb = (a.get("ks") or {}).get("spec"), (b.get("ks") or {}).get("spec")
    if not sa or not sb:
        return None
    x, y = np.array(sa) - np.mean(sa), np.array(sb) - np.mean(sb)
    corr = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
    da, db = a["ks"]["decay_ms"], b["ks"]["decay_ms"]
    dsim = 1 - min(1.0, abs(da - db) / max(da, db, 1.0))
    return 0.65 * (corr + 1) / 2 + 0.35 * dsim


def pair_bars(a: dict, b: dict, auto: bool, default: int) -> int:
    """Довжина перекриття: схожі бочки й сумісні тональності дають довгий перехід, несхожі короткий."""
    if not auto:
        return default
    sim = kick_similarity(a, b)
    bars = 16 if (sim is None or sim >= 0.85) else (8 if sim >= 0.7 else 4)
    if key_cost(a["key"], b["key"]) > 0.6:
        bars = min(bars, 8)
    return bars


def choose_downbeat(t: dict):
    """Сильна доля за трьома незалежними ознаками: нейромережа, початок файлу, вхід бочки.
    Повертає (зсув у бітах 0..3, пояснення)."""
    votes, notes = {}, []

    def vote(v, w, name):
        votes[v % 4] = votes.get(v % 4, 0.0) + w
        notes.append(f"{name} {v % 4:+d}")

    if t.get("conf_m", 0) >= 0.6:
        vote(t["phi_m"], 1.0 if t["conf_m"] >= 0.85 else 0.7, f"модель({t['conf_m']:.0%})")
    k0 = int(round((t["start"] + t["g0"]) / t["p"]))        # номер біта від початку файлу
    vote(-k0, 0.81, "початок файлу")
    ks = t.get("ks") or {}
    if ks.get("t_first") is not None:
        k_first = int(round((ks["t_first"] - t["g0"]) / t["p"]))
        vote(k_first, 0.8, "вхід бочки")
    best = max(votes, key=votes.get)
    agree = sum(1 for n in notes if n.endswith(f"{best:+d}"))
    return best, f"{', '.join(notes)} -> {best:+d} ({agree} з {len(notes)} збігаються)"


def apply_shifts(tracks: list, shifts: list, mode: str) -> None:
    """Зсуває початок такту: автоматично (--downbeat auto) і/або вручну (--shift)."""
    for t in tracks:
        beats = 0
        if mode == "model":
            if t.get("conf_m", 0) >= 0.6:
                beats = t["phi_m"]
            else:
                print(f"  Увага: модель не впевнена щодо сильної долі в '{t['name']}' "
                      f"({t.get('conf_m', 0):.0%}), лишаю без зсуву")
        elif mode == "house":
            beats, t["dbinfo"] = choose_downbeat(t)
        elif mode == "auto" and t.get("phi") and t.get("conf", 0) >= 1.3:
            beats = t["phi"]
        for part, val in shifts:
            if part.lower() in t["name"].lower():
                beats = val                          # вручну: будь-яка кількість бітів, також від'ємна
        t["shift"] = beats
        if beats:
            t["g0"] += beats * t["p"]
            t["n_bars"] = int(((t["end"] - t["start"]) - t["g0"]) / (4 * t["p"]))


def analyze_all(files: list, lo: float, hi: float, cache_path: str, use_model: bool = False,
                model_required: bool = True) -> list:
    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}
    out = []
    for i, path in enumerate(files, 1):
        st = os.stat(path)
        key = f"v2|{os.path.basename(path)}|{st.st_size}|{int(st.st_mtime)}|{lo}|{hi}"
        if key not in cache:
            print(f"Аналізую {i}/{len(files)}: {os.path.basename(path)}")
            cache[key] = analyze(path, lo, hi)
        if "phi" not in cache[key]:
            print(f"Уточнюю сильну долю {i}/{len(files)}: {os.path.basename(path)}")
            add_downbeat(cache[key])
        if "ks" not in cache[key]:
            print(f"Аналізую структуру бочки {i}/{len(files)}: {os.path.basename(path)}")
            add_kick_structure(cache[key])
        if use_model and ("phi_m" not in cache[key] or "md" not in cache[key]) and not _MODEL.get("missing"):
            print(f"Нейромережа визначає сильну долю {i}/{len(files)}: {os.path.basename(path)}")
            add_downbeat_model(cache[key], model_required)
        out.append(cache[key])
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    return out


# ---------- порядок ----------

def key_cost(a: str, b: str) -> float:
    na, la, nb, lb = int(a[:-1]), a[-1], int(b[:-1]), b[-1]
    ds = (nb - na) % 12                      # крок по колесу вгору
    d = min(ds, 12 - ds)
    if la == lb:
        if d <= 1:
            return 0.2 * d
        if ds == 2:                          # +2: підйом енергії
            return 0.6
        if ds == 10:                         # -2: спад, гірше
            return 1.0
        return 2.0 + 0.2 * d
    return 0.3 if d == 0 else (1.2 if d == 1 else 2.5 + 0.2 * d)


def key_label(c: float) -> str:
    if c <= 0.3:
        return "сумісні"
    if c <= 0.6:
        return "+2 (підйом енергії)"
    return "НЕ сумісні"


def trans_cost(a: dict, b: dict, ignore_bpm: bool = False) -> float:
    """Вартість переходу a -> b (спад BPM рахується окремо в best_order)."""
    if ignore_bpm:
        return KEY_W * key_cost(a["key"], b["key"])
    d = b["bpm"] - a["bpm"]
    c = KEY_W * key_cost(a["key"], b["key"]) + abs(d) * JUMP_W
    if abs(d) > MAX_JUMP:
        c += 1000
    return c


def apply_overrides(tracks: list, bpm_sets: list, nudges: list) -> None:
    """Ручні поправки: --bpm-set "назва=BPM" і --nudge "назва=мс" (зсув сітки, + пізніше)."""
    for t in tracks:
        for part, val in bpm_sets:
            if part.lower() in t["name"].lower():
                t["bpm"], t["p"] = val, 60.0 / val
        for part, ms in nudges:
            if part.lower() in t["name"].lower():
                t["g0"] += ms / 1000.0
        while t["g0"] < 0:
            t["g0"] += t["p"]
        t["n_bars"] = int(((t["end"] - t["start"]) - t["g0"]) / (4 * t["p"]))


def write_check(t: dict, idx: int, folder: str) -> str:
    """Фрагмент у 16 тактів із клацаннями на знайдених бітах: високе клацання = перша доля такту."""
    audio = decode(t["path"], SR, 2)[int(t["start"] * SR): int(t["end"] * SR)]
    bar = 4 * t["p"]
    start_bar = (int(t["n_bars"] * 0.4) // 8) * 8
    s0 = int(round((t["g0"] + start_bar * bar) * SR))
    seg = audio[s0: s0 + int(round(16 * bar * SR))]
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-9
    seg = seg * min(0.15 / rms, 0.8 / (float(np.max(np.abs(seg))) + 1e-9))
    c = int(0.03 * SR)
    tt = np.arange(c) / SR
    hi = (np.sin(2 * np.pi * 2000 * tt) * np.exp(-tt * 60)).astype(np.float32)
    lo = (np.sin(2 * np.pi * 1000 * tt) * np.exp(-tt * 80)).astype(np.float32)
    clicks = np.zeros_like(seg)
    for k in range(64):
        pos = int(round(k * t["p"] * SR))
        if pos + c > len(clicks):
            break
        clicks[pos:pos + c] += ((hi * 0.7) if k % 4 == 0 else (lo * 0.35))[:, None]
    safe = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in t["name"])[:50]
    path = os.path.join(folder, f"{idx:02d}_{safe}.mp3")
    enc = open_encoder(path)
    emit(enc, seg + clicks)
    enc.stdin.close()
    enc.wait()
    return path


def resolve_order(tracks: list, spec: str) -> list:
    """Ручний порядок: частини назв через ';' у потрібній послідовності."""
    order = []
    for part in [x.strip() for x in spec.split(";") if x.strip()]:
        hits = [i for i, t in enumerate(tracks) if part.lower() in t["name"].lower()]
        if len(hits) != 1:
            names = "; ".join(tracks[i]["name"] for i in hits) or "-"
            sys.exit(f"'{part}': знайдено збігів {len(hits)} (потрібен рівно один): {names}")
        if hits[0] in order:
            sys.exit(f"'{part}' вказано двічі.")
        order.append(hits[0])
    if len(order) < 2:
        sys.exit("У --order потрібно вказати щонайменше 2 треки.")
    return order


def best_order(tr: list, tol: float = 0.3, ignore_bpm: bool = False) -> list:
    n = len(tr)
    if n > 14:
        return sorted(range(n), key=lambda i: tr[i]["bpm"])
    low = min(t["bpm"] for t in tr)
    cost = [[trans_cost(tr[a], tr[b], ignore_bpm) if a != b else 1e18 for b in range(n)] for a in range(n)]
    dp = {(1 << i, i): (0.0 if ignore_bpm else max(0.0, tr[i]["bpm"] - low) * JUMP_W, None)
          for i in range(n)}
    for mask in range(1, 1 << n):
        # найвищий BPM серед уже використаних треків: нижче нього не опускаємось
        peak = max(tr[i]["bpm"] for i in range(n) if mask >> i & 1)
        for last in range(n):
            if (mask, last) not in dp:
                continue
            c0 = dp[(mask, last)][0]
            for nxt in range(n):
                if mask >> nxt & 1:
                    continue
                key = (mask | 1 << nxt, nxt)
                c = c0 + cost[last][nxt] + (0.0 if ignore_bpm else DEC_W * max(0.0, peak - tr[nxt]["bpm"] - tol))
                if key not in dp or c < dp[key][0]:
                    dp[key] = (c, (mask, last))
    full = (1 << n) - 1
    state = min(((full, i) for i in range(n)), key=lambda s: dp[s][0])
    order = []
    while state:
        order.append(state[1])
        state = dp[state][1]
    return order[::-1]


# ---------- рендер ----------

_BACKEND = {}


def stretch_backend() -> str:
    """rubberband (точніший, якщо є у ffmpeg) або atempo. Можна задати змінною AUTOMIX_STRETCH."""
    if "name" not in _BACKEND:
        forced = os.environ.get("AUTOMIX_STRETCH", "")
        if forced in ("rubberband", "atempo"):
            _BACKEND["name"] = forced
        else:
            r = subprocess.run([ff(), "-hide_banner", "-filters"], capture_output=True)
            txt = r.stdout.decode("utf-8", errors="ignore")
            _BACKEND["name"] = "rubberband" if " rubberband " in txt else "atempo"
    return _BACKEND["name"]


def stretch(x: np.ndarray, ratio: float) -> np.ndarray:
    """Змінює темп без зміни висоти тону. ratio > 1 швидше."""
    if abs(ratio - 1) < 1e-4:
        return x.copy()
    if stretch_backend() == "rubberband":
        flt = (f"rubberband=tempo={ratio:.6f}:transients=crisp:phase=laminar:"
               f"window=short:channels=together")
    else:
        flt = f"atempo={ratio:.6f}"
    cmd = [ff(), "-nostdin", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
           "-af", flt, "-f", "f32le", "-loglevel", "error", "-"]
    r = subprocess.run(cmd, input=x.astype(np.float32).tobytes(), capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(r.stderr.decode("utf-8", errors="ignore"))
    return np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2).copy()


def calibrate_delta(ratio: float = 1.01) -> float:
    """Вимірює, на скільки atempo зсуває вміст: після розтягу подія τ опиняється в τ/ratio - delta."""
    from scipy.signal import find_peaks
    c = int(0.004 * SR)
    t = np.arange(c) / SR
    burst = (np.sin(2 * np.pi * 3000 * t) * np.hanning(c)).astype(np.float32)
    y = np.zeros((int(14 * SR), 2), dtype=np.float32)
    pos = [int(SR * (1.0 + 0.5 * k)) for k in range(24)]
    for q in pos:
        y[q:q + c] += burst[:, None]
    env = np.abs(stretch(y, ratio)[:, 0])
    pk, _ = find_peaks(env, height=0.5 * env.max(), distance=int(0.2 * SR))
    obs = pk / SR
    if len(obs) < 10:
        return 0.020
    exp = np.array([(q + c / 2) / SR / ratio for q in pos])
    diffs = [exp[i] - obs[np.argmin(np.abs(obs - exp[i]))] for i in range(3, 21)]
    return float(np.median(diffs))


def local_grid(audio: np.ndarray, t_exp: float, back: float, fwd: float, bpm0: float, md=None):
    """Біт-сітка навколо переходу по самому звуку: локальний BPM і час біта, найближчого до t_exp.
    Не залежить від глобального BPM треку (діапазон пошуку ±8%). Якщо є сильні долі від моделі (md, секунди
    від початку обрізаного треку), початок такту береться з них."""
    from scipy.ndimage import gaussian_filter1d
    a = max(0, int((t_exp - back) * SR))
    b = min(len(audio), int((t_exp + fwd) * SR))
    if b - a < 12 * SR:
        return None
    env, fs = kick_env_ex(audio[a:b], SR)
    idx = np.arange(len(env), dtype=np.float64)

    def fold(bpm):
        P = fs * 60.0 / bpm
        nb = int(P) + 1
        prof = np.bincount(np.minimum((idx % P).astype(int), nb - 1), weights=env, minlength=nb)
        prof = gaussian_filter1d(prof, 2.0, mode="wrap")
        j = int(prof.argmax())
        return float(prof[j]), float(prof.mean()), j, nb, prof

    best = (-1.0, bpm0)
    for bpm in np.arange(bpm0 * 0.92, bpm0 * 1.08, 0.05):
        sc = fold(bpm)[0]
        if sc > best[0]:
            best = (sc, float(bpm))
    for bpm in np.arange(best[1] - 0.08, best[1] + 0.08, 0.005):
        sc = fold(bpm)[0]
        if sc > best[0]:
            best = (sc, float(bpm))
    sc, mean, j, nb, prof = fold(best[1])
    conf = sc / (mean + 1e-12)
    if conf < 2.0 or float(prof[(j + nb // 2) % nb]) > 0.7 * sc:      # немає чіткої бочки або півбіт неоднозначний
        return None
    p_loc = 60.0 / best[1]
    t_ref = a / SR + j / fs
    pos = (t_exp - t_ref) / p_loc
    k0 = int(round(pos))
    k_s = k0
    if md is not None and len(md):
        d = md[(md > t_exp - 24.0) & (md < t_exp + 24.0)]
        if len(d) >= 4:
            kk = (d - t_ref) / p_loc
            r = np.round(kk)
            ok = np.abs(kk - r) < 0.25
            if ok.sum() >= 4:
                cnt = np.bincount(r[ok].astype(int) % 4, minlength=4)
                psi = int(cnt.argmax())
                if cnt[psi] / cnt.sum() >= 0.6:                         # початок такту за моделлю
                    k_s = min((k for k in range(k0 - 2, k0 + 3) if k % 4 == psi), key=lambda k: abs(k - pos))
    return {"bpm": best[1], "t_beat": t_ref + k_s * p_loc, "conf": conf, "shift_beats": k_s - k0}


def entry_plan(t: dict, O: int, entry: str):
    """(такт входу треку, зсув фази фрази). Потрібно, щоб попередній трек вийшов на тій самій фазі фрази."""
    kb = kick_bars(t) if entry == "kick" else None
    in_bar = max(0, kb[0] - O // 2) if kb else 0
    anchor = kb[0] % 8 if kb else 0
    return in_bar, (in_bar - anchor) % 8


def cut_stretched(audio: np.ndarray, s: int, e: int, ratio: float, ext: int) -> np.ndarray:
    """Діапазон [s, e) оригіналу після розтягу в ratio, точно за положенням.
    Беремо запас LEAD з обох боків і обрізаємо за виміряним зсувом atempo."""
    a, b = s - LEAD, e + LEAD
    seg = audio[max(a, 0): min(b, len(audio))]
    pl, pr = max(0, -a), max(0, b - len(audio))
    if pl or pr:
        seg = np.pad(seg, ((pl, pr), (0, 0)))
    st = stretch(seg, ratio)
    if abs(ratio - 1) < 1e-4:
        i0, ln = LEAD, e - s
    else:
        i0 = int(round(LEAD / ratio - DELTA[0] * SR))
        ln = int(round((e - s) / ratio))
    out = st[i0: i0 + ln + ext]
    if len(out) < ln + ext:
        out = np.pad(out, ((0, ln + ext - len(out)), (0, 0)))
    return out


def render_track(t: dict, r_in, r_out, O: int, K: int = 4, S: int = 2, body: float = 1.0,
                 O_out: int = None, entry: str = "kick", out_phase: int = 0, local: bool = True):
    """Повертає (аудіо, довжина вступного перекриття, початок хвоста для переходу)."""
    audio = decode(t["path"], SR, 2)
    audio = audio[int(t["start"] * SR): int(t["end"] * SR)]
    rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-9
    peak = float(np.max(np.abs(audio))) + 1e-9
    audio = audio * min(0.15 / rms, 0.95 / peak)          # вирівнювання гучності

    bar, g0, n = 4 * t["p"], t["g0"], t["n_bars"]
    O_out = O if O_out is None else O_out
    kb = kick_bars(t) if entry == "kick" else None
    in_bar, out_bar = 0, None

    def nat(b):
        return int(round((g0 + b * bar) * SR))

    segs, b = [], 0
    plan = {"in_bar": 0, "out_bar": None}
    md = (np.asarray(t["md"], dtype=float) - t["start"]) if t.get("md") else None
    r_in_eff, r_out_eff = r_in, r_out
    if r_in:
        if kb is not None:
            in_bar = max(0, kb[0] - O // 2)                 # бочка заходить на обміні басами
        s_in, e_in = nat(in_bar), nat(in_bar + O)
        if local:
            info = local_grid(audio, s_in / SR, 4.0, max(40.0, O * bar + 6.0), t["bpm"], md)
            if info:                                         # сітка перекриття по самому звуку
                s_in = int(round(info["t_beat"] * SR))
                e_in = s_in + int(round(O * 4 * 60.0 / info["bpm"] * SR))
                r_in_eff = r_in * t["bpm"] / info["bpm"]
                plan["in_loc"] = (info["bpm"], (s_in - nat(in_bar)) / SR * 1000.0, info["shift_beats"])
        segs.append((s_in, e_in, r_in_eff))
        b = in_bar + O
        for j in range(K):                                   # плавний вихід на власний темп
            segs.append((e_in if j == 0 else nat(b), nat(b + S),
                         r_in_eff + (body - r_in_eff) * (j + 1) / (K + 1)))
            b += S
        plan["in_bar"] = in_bar
    if r_out:
        limit, anchor = n - O_out - 2, 0
        if kb is not None:
            anchor = kb[0] % 8                              # фрази рахуємо від входу бочки
            limit = min(limit, kb[1] + 1 - O_out // 2)      # бочка має звучати до обміну басами
        out_bar = ((limit - anchor - out_phase) // 8) * 8 + anchor + out_phase   # та сама фаза фрази, що й у B
        out_bar = max(out_bar, b + K * S)
        if out_bar + O_out > n:
            raise RuntimeError(f"Трек '{t['name']}' закороткий для переходу ({n} тактів)")
        s_out, e_out = nat(out_bar), nat(out_bar + O_out)
        if local:
            info = local_grid(audio, s_out / SR, 30.0, O_out * bar + 6.0, t["bpm"], md)
            if info:
                s_out = int(round(info["t_beat"] * SR))
                e_out = s_out + int(round(O_out * 4 * 60.0 / info["bpm"] * SR))
                r_out_eff = r_out * t["bpm"] / info["bpm"]
                plan["out_loc"] = (info["bpm"], (s_out - nat(out_bar)) / SR * 1000.0, info["shift_beats"])
        segs.append((nat(b), nat(out_bar - K * S), body))
        b = out_bar - K * S
        for j in range(K):                                   # плавний вхід у темп переходу
            segs.append((nat(b), s_out if j == K - 1 else nat(b + S),
                         body + (r_out_eff - body) * (j + 1) / (K + 1)))
            b += S
        segs.append((s_out, e_out, r_out_eff))
        plan["out_bar"] = out_bar
    else:
        segs.append((nat(b), len(audio), body))
    t["_plan"] = plan
    out, bounds = None, []
    for idx, (s0, e0, rt) in enumerate(segs):
        last = idx == len(segs) - 1
        st = cut_stretched(audio, s0, e0, rt, 0 if last else XF)
        if out is None:
            out = st
        else:
            start = len(out) - XF
            f = np.linspace(0, 1, XF, dtype=np.float32)[:, None]
            out[start:start + XF] = out[start:start + XF] * (1 - f) + st[:XF] * f
            bounds.append(start)
            out = np.concatenate([out, st[XF:]])
    l_in = bounds[0] if r_in else 0
    tail_start = bounds[-1] if r_out else len(out)
    return out, l_in, tail_start


def kick_env_ex(x: np.ndarray, sr: int = SR):
    """Огинаюча ударів (бочка): низькі частоти без повільного басу. Повертає (огинаюча, її частота в Гц)."""
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import gaussian_filter1d
    m = x.mean(axis=1) if x.ndim == 2 else x
    lo = sosfiltfilt(butter(4, 150, "low", fs=sr, output="sos"), m)
    k = sr // 1000
    n = len(lo) // k
    e = gaussian_filter1d(np.abs(lo[:n * k]).reshape(n, k).mean(axis=1), 2.0)
    return np.maximum(e - gaussian_filter1d(e, 40.0), 0.0), sr / k


def kick_env(x: np.ndarray) -> np.ndarray:
    return kick_env_ex(x)[0]


def align_lag(a: np.ndarray, b: np.ndarray, beat_ms: float, parts: int = 4):
    """На скільки мс удари B запізнюються відносно ударів A у перекритті (мінус = B раніше).
    Повертає (зсув у мс, якість 0..1, дрейф у мс/с). Оцінка по частинах перекриття."""
    ea, eb = kick_env(a), kick_env(b)
    n = min(len(ea), len(eb))
    R = int(min(beat_ms / 2 - 5, 200))
    seg = n // parts
    res = []
    for w in range(parts):
        s0, e0 = w * seg, (w + 1) * seg
        if e0 - s0 < 2000 or s0 + R < 0 or e0 - R > n - R:
            continue
        A = ea[s0 + R: e0 - R]
        if len(A) < 500 or A.max() < 0.15 * ea.max():
            continue
        best, bl = -1.0, 0
        for lag in range(-R, R + 1):
            B = eb[s0 + R + lag: e0 - R + lag]
            if len(B) != len(A) or B.max() < 0.15 * eb.max():
                continue
            c = float(A @ B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12)
            if c > best:
                best, bl = c, lag
        if best >= 0.3:
            res.append((bl, best, (s0 + e0) / 2000.0))
    if not res:
        return 0, 0.0, 0.0
    lags = np.array([r[0] for r in res], dtype=float)
    slope = float(np.polyfit([r[2] for r in res], lags, 1)[0]) if len(res) >= 3 else 0.0
    lag = int(round(float(np.median(lags))))
    return (0 if abs(lag) < 2 else lag), float(np.mean([r[1] for r in res])), slope


def shift_start(audio: np.ndarray, L: int) -> np.ndarray:
    """L > 0: відкинути перші L семплів (трек стає раніше); L < 0: додати тишу на початку."""
    if L > 0:
        return audio[L:]
    return np.pad(audio, ((-L, 0), (0, 0)))


def blend(a: np.ndarray, b: np.ndarray, O: int, swap_ms: float = 20.0, lead_ms: float = 40.0) -> np.ndarray:
    """Перехід: високі частоти плавно перетікають, а баси міняються миттєво на сильній долі
    (у момент, коли бочка попереднього треку вже згасла), тож дві бочки ніколи не звучать разом."""
    from scipy.signal import butter, sosfiltfilt
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    sos = butter(4, 180, "low", fs=SR, output="sos")
    a_lo = sosfiltfilt(sos, a, axis=0).astype(np.float32)
    b_lo = sosfiltfilt(sos, b, axis=0).astype(np.float32)
    a_hi, b_hi = a - a_lo, b - b_lo
    u = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    if swap_ms > 0:
        w = max(int(swap_ms * SR / 1000.0), 8)
        c = n / 2.0 - lead_ms * SR / 1000.0                  # трохи перед ударом середини переходу
        x = np.clip((np.arange(n, dtype=np.float64) - c) / w + 0.5, 0, 1)
        sw = (x * x * (3 - 2 * x)).astype(np.float32)[:, None]
    else:
        sw = np.clip((u - 0.5) * O + 0.5, 0, 1)             # повільний обмін за ~1 такт
        sw = sw * sw * (3 - 2 * sw)
    return (a_lo * (1 - sw) + b_lo * sw +
            a_hi * np.cos(np.pi / 2 * u) + b_hi * np.sin(np.pi / 2 * u))


def soft_clip(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return np.where(ax > 0.9, np.sign(x) * (0.9 + 0.1 * np.tanh((ax - 0.9) / 0.1)), x)


def open_encoder(out: str):
    cmd = [ff(), "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-loglevel", "error"]
    if out.lower().endswith(".mp3"):
        cmd += ["-c:a", "libmp3lame", "-b:a", BITRATE[0]]
    return subprocess.Popen(cmd + [out], stdin=subprocess.PIPE)


class RawSink:
    """Пише сирий float32 у тимчасовий файл, щоб виміряти мікс перед кодуванням."""
    def __init__(self, path: str):
        self.stdin = open(path, "wb")

    def wait(self):
        return 0


def emit(proc, x: np.ndarray, clip: bool = True) -> int:
    y = soft_clip(x) if clip else x
    proc.stdin.write(y.astype(np.float32).tobytes())
    return len(x)


# ---------- мастеринг: гучність, true peak, легкий лімітер ----------

def run_ebur(src: list, chain: str = "") -> dict:
    """EBU R128 через ffmpeg: інтегральна гучність (LUFS), true peak (dBTP), LRA."""
    af = (chain + "," if chain else "") + "ebur128=peak=true"
    cmd = [ff(), "-nostdin", "-hide_banner", "-nostats"] + src + ["-af", af, "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True)
    txt = r.stderr.decode("utf-8", errors="ignore")
    k = txt.rfind("Summary:")
    if r.returncode != 0 or k < 0:
        raise RuntimeError("Не вдалося виміряти гучність (ffmpeg):\n" + txt[-700:])
    sm = txt[k:]

    def grab(pattern: str) -> float:
        m = re.search(pattern, sm)
        if not m:
            raise RuntimeError("Не вдалося розібрати вихід ebur128:\n" + sm[-700:])
        return float(m.group(1))

    return {"I": grab(r"\bI:\s+(-?[\d.]+) LUFS"), "lra": grab(r"LRA:\s+(-?[\d.]+) LU"),
            "tp": grab(r"Peak:\s+(-?[\d.]+) dBFS")}


def level_stats(src: list):
    """(пік dBFS, RMS dBFS, crest dB) усього файлу, crest = пік - RMS."""
    cmd = [ff(), "-nostdin", "-loglevel", "error"] + src + ["-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    peak, ss, n, rest = 0.0, 0.0, 0, b""
    while True:
        buf = proc.stdout.read(SR * 8 * 10)
        if not buf:
            break
        buf = rest + buf
        m = len(buf) // 4 * 4
        rest = buf[m:]
        a = np.frombuffer(buf[:m], dtype=np.float32)
        if len(a):
            peak = max(peak, float(np.abs(a).max()))
            ss += float(np.sum(a.astype(np.float64) ** 2))
            n += len(a)
    proc.wait()
    rms = math.sqrt(ss / max(n, 1)) + 1e-12
    pk = peak + 1e-12
    return 20 * math.log10(pk), 20 * math.log10(rms), 20 * math.log10(pk / rms)


def limiter_chain(gain_db: float, limit: float) -> str:
    """Підсилення і легкий лімітер із випередженням 5 мс та автоматичним релізом."""
    return (f"volume={gain_db:.3f}dB,alimiter=limit={limit:.5f}:attack=5:release=120:"
            f"level=0:asc=1:asc_level=0.5")


def master_stage(raw: str, out: str, mode: str, target: float, ceiling: float,
                 gain_db: float = 1.0) -> None:
    src = ["-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", raw]
    say("Вимірюю гучність міксу...")
    before = run_ebur(src)
    pk0, rms0, crest0 = level_stats(src)
    if mode == "gain":                                   # лише фіксоване підсилення, без іншої обробки
        g = gain_db
        chain = f"volume={g:.3f}dB"
        say(f"Мастеринг: лише {g:+.2f} dB (без лімітера та іншої обробки)")
        say(f"  очікується: {before['I'] + g:.1f} LUFS, true peak {before['tp'] + g:.1f} dBTP")
        if before["tp"] + g > 0.0:
            say("  Увага: піки перевищать 0 dBFS, буде кліппінг. Зменши --gain.")
        elif before["tp"] + g > ceiling + 0.05:
            say(f"  Увага: піки вищі за {ceiling:.1f} dBTP. Для чистої стелі зменш --gain "
                  f"до {ceiling - before['tp']:+.1f} або використай --master peak.")
    elif mode == "peak":
        g = ceiling - before["tp"]                       # піднімаємо рівно до стелі true peak
        chain = f"volume={g:.3f}dB"
        say(f"Мастеринг: підсилення {g:+.2f} dB без лімітера, піки до {ceiling:.1f} dBTP")
    else:
        g = target - before["I"]
        limit = 10 ** ((ceiling - 0.8) / 20)             # запас на міжвибіркові піки
        hist = []
        for it in range(5):
            chain = limiter_chain(g, limit)
            m = run_ebur(src, chain)
            err, over = target - m["I"], m["tp"] - ceiling
            say(f"  підбір {it + 1}: {m['I']:.2f} LUFS, true peak {m['tp']:.2f} dBTP (підсилення {g:+.2f} dB)")
            if abs(err) <= 0.3 and over <= 0.05:
                break
            hist.append((g, m["I"]))
            slope = 0.5                                  # лімітер «з'їдає» частину підсилення
            if len(hist) >= 2 and abs(hist[-1][0] - hist[-2][0]) > 0.05:
                slope = (hist[-1][1] - hist[-2][1]) / (hist[-1][0] - hist[-2][0])
                slope = min(max(slope, 0.2), 1.0)
            g += err / slope
            if over > 0.05:
                limit *= 10 ** (-over / 20)
        chain = limiter_chain(g, limit)
        say(f"Мастеринг: легкий лімітер, ціль {target:.1f} LUFS, піки до {ceiling:.1f} dBTP")
    cmd = [ff(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"] + src + ["-af", chain, "-ar", str(SR)]
    if out.lower().endswith(".mp3"):
        cmd += ["-c:a", "libmp3lame", "-b:a", BITRATE[0]]
    r = subprocess.run(cmd + [out], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("Не вдалося закодувати мікс:\n" + r.stderr.decode("utf-8", errors="ignore")[-700:])
    after = run_ebur(["-i", out])
    pk1, rms1, crest1 = level_stats(["-i", out])
    say(f"  до:    {before['I']:6.1f} LUFS | true peak {before['tp']:5.1f} dBTP | crest {crest0:4.1f} дБ | LRA {before['lra']:.1f}")
    say(f"  після: {after['I']:6.1f} LUFS | true peak {after['tp']:5.1f} dBTP | crest {crest1:4.1f} дБ | LRA {after['lra']:.1f}")
    if mode != "gain" and after["tp"] > ceiling + 0.1:
        say(f"  Увага: після кодування піки вищі за {ceiling:.1f} dBTP на {after['tp'] - ceiling:.1f} dB "
              f"(кодек додає міжвибіркові піки). Для суворої стелі вкажи --ceiling {ceiling - 0.5:.1f} або вихід .wav.")
    if mode == "limit" and crest0 - crest1 > 3.0:
        say(f"  Увага: crest впав на {crest0 - crest1:.1f} дБ, лімітер працює відчутно. "
              f"Для м'якшого звучання знизь ціль (наприклад --lufs {target - 1:.1f}).")


def build_mix(tracks: list, order: list, out: str, O: int, tempo: float = 0.0,
              align: str = "off", pair_align: list = None, delays: list = None,
              master: str = "gain", lufs: float = -12.5, ceiling: float = -1.1,
              gain_db: float = 1.0, bars_auto: bool = False, entry: str = "kick",
              swap_ms: float = 20.0, local: bool = True) -> list:
    DELTA[0] = calibrate_delta()
    say(f"Розтяг темпу: {stretch_backend()}, калібрування зсуву: {DELTA[0] * 1000:.1f} мс")
    ver = subprocess.run([ff(), "-version"], capture_output=True).stdout.decode("utf-8", "ignore").splitlines()
    say(f"  ffmpeg: {ff()} ({ver[0][:60] if ver else '?'})")
    for var in ("AUTOMIX_STRETCH", "IMAGEIO_FFMPEG_EXE"):
        if os.environ.get(var):
            say(f"  Увага: у цьому вікні PowerShell задано {var}={os.environ[var]}")
    if stretch_backend() == "atempo":
        why = ("примусово через змінну AUTOMIX_STRETCH" if os.environ.get("AUTOMIX_STRETCH") == "atempo"
               else "бо у твоєму ffmpeg немає rubberband")
        say(f"  Увага: розтяг іде через atempo ({why}).\n"
              "  На реальній музиці він може зсувати біти до ~10 мс (чути як «паровоз»).")
    Op = [pair_bars(tracks[order[j]], tracks[order[j + 1]], bars_auto, O) for j in range(len(order) - 1)]
    master_on = master != "off"
    raw = out + ".tmp.f32"
    enc = RawSink(raw) if master_on else open_encoder(out)
    written, starts, tail = 0, [], None
    for idx, ti in enumerate(order):
        t = tracks[ti]
        prv = tracks[order[idx - 1]] if idx > 0 else None
        nxt = tracks[order[idx + 1]] if idx + 1 < len(order) else None
        if tempo:                                            # увесь мікс на одному темпі
            body = tempo / t["bpm"]
            r_in = body if prv else None
            r_out = body if nxt else None
            if abs(body - 1) > 0.04:
                say(f"  Увага: '{t['name']}' розтягується на {(body - 1) * 100:+.1f}% "
                      f"(понад 4% якість помітно падає)")
        else:                                                # темп плавно зростає між треками
            body = 1.0
            r_in = ((prv["bpm"] + t["bpm"]) / 2) / t["bpm"] if prv else None
            r_out = ((t["bpm"] + nxt["bpm"]) / 2) / t["bpm"] if nxt else None
            for r in (r_in, r_out):
                if r and abs(r - 1) > 0.08:
                    say(f"  Увага: сильна зміна темпу ({(r - 1) * 100:+.1f}%) у '{t['name']}'")
        O_in = Op[idx - 1] if prv else O
        O_out = Op[idx] if nxt else O
        say(f"Змішую {idx + 1}/{len(order)}: {t['name']}")
        out_phase = entry_plan(nxt, O_out, entry)[1] if nxt else 0
        audio, l_in, tail_start = render_track(t, r_in, r_out, O_in, body=body, O_out=O_out, entry=entry,
                                               out_phase=out_phase, local=local)
        if prv:
            sim = kick_similarity(prv, t)
            plan = t.get("_plan", {})
            say(f"  Перехід {idx}: перекриття {O_in} тактів, B заходить із такту {plan.get('in_bar', 0)}"
                + (f", схожість бочки/басу {sim:.2f}" if sim is not None else "")
                + f", тональності: {key_label(key_cost(prv['key'], t['key']))}")
            for who, tr_, key_ in (("A (кінець)", prv, "out_loc"), ("B (початок)", t, "in_loc")):
                loc = tr_.get("_plan", {}).get(key_)
                if loc:
                    say(f"    {who}: локальний BPM {loc[0]:.2f} (у списку {tr_['bpm']:.2f}), "
                        f"початок перекриття {loc[1]:+.0f} мс"
                        + (f", такт за моделлю {loc[2]:+d} біт" if loc[2] else ""))
                else:
                    say(f"    {who}: локальну сітку не визначено, використано глобальну")
        starts.append(written)
        if prv:
            n_ov = min(len(tail), l_in)
            beat_ms = 60000.0 / (tempo or (prv["bpm"] + t["bpm"]) / 2)

            def hit(pa, pb):
                return pa.lower() in prv["name"].lower() and pb.lower() in t["name"].lower()

            pair_hit = any(hit(pa, pb) for pa, pb in (pair_align or []))
            manual = next((ms for pa, pb, ms in (delays or []) if hit(pa, pb)), None)
            mode = "on" if (align == "on" or pair_hit) else align
            if manual is None and mode != "off":
                lag, q, slope = align_lag(tail[:n_ov], audio[:n_ov], beat_ms)
                say(f"  Вимірювання бочок у переході {idx}: B відносно A {lag:+d} мс, "
                      f"дрейф {slope:+.2f} мс/с, збіг {q:.2f}")
            if manual is None and mode == "on":
                total_rel = 0.0
                for _ in range(3):                  # до 3 кроків уточнення темпу в переході
                    if abs(slope) < 0.5 or q < 0.5:
                        break
                    step = max(-0.01, min(0.01, slope / 1000.0))
                    total_rel = (1 + total_rel) * (1 + step) - 1
                    audio, l_in, tail_start = render_track(t, r_in * (1 + total_rel), r_out, O_in, body=body,
                                                           O_out=O_out, entry=entry,
                                                           out_phase=out_phase, local=local)
                    n_ov = min(len(tail), l_in)
                    lag, q, slope = align_lag(tail[:n_ov], audio[:n_ov], beat_ms)
                if total_rel:
                    say(f"    підлаштовано темп '{t['name']}' у переході на {total_rel * 100:+.2f}%")
                if lag:
                    L = int(round(lag * SR / 1000.0))
                    audio = shift_start(audio, L)
                    tail_start -= L
                    say(f"    автопідгонка: '{t['name']}' посунуто на {-lag:+d} мс")
            if manual is not None:                  # ручна затримка: + = B звучить пізніше
                L = -int(round(manual * SR / 1000.0))
                audio = shift_start(audio, L)
                tail_start -= L
                say(f"  Ручна поправка в переході {idx}: '{t['name']}' посунуто на {manual:+.0f} мс")
            written += emit(enc, blend(tail, audio[:l_in], O_in, swap_ms), clip=not master_on)
        body = audio[l_in:tail_start]
        if not nxt:                                          # затухання в кінці міксу
            fade = min(len(body), 6 * SR)
            body[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        written += emit(enc, body, clip=not master_on)
        tail = audio[tail_start:] if nxt else None
    enc.stdin.close()
    enc.wait()
    if master_on:
        try:
            master_stage(raw, out, master, lufs, ceiling, gain_db)
        finally:
            if os.path.exists(raw):
                os.remove(raw)
    return [s / SR for s in starts]


def selftest() -> None:
    """Змішує два синтетичні треки з бочками (A у лівому каналі, B у правому) і міряє, наскільки
    збіглись біти в переході. Перевіряє саме твій ffmpeg і розтяг темпу."""
    import contextlib
    import io
    import shutil
    import tempfile
    import wave
    from scipy.signal import butter, sosfiltfilt, find_peaks

    print("Самоперевірка: змішую два синтетичні треки (122 і 124 BPM) і міряю збіг бітів...")
    tmp = tempfile.mkdtemp()

    def make(name, bpm, ch):
        p = 60 / bpm
        nbars = 64
        dur = nbars * 4 * p + 3
        n = int(dur * SR)
        y = np.zeros(n, dtype=np.float32)
        k = int(0.18 * SR)
        kt = np.arange(k) / SR
        kick = (np.sin(2 * np.pi * (55 + 90 * np.exp(-kt * 45)) * kt) * np.exp(-kt * 16)
                + 0.8 * np.sin(2 * np.pi * 3500 * kt) * np.exp(-kt * 700)).astype(np.float32)
        for b in range(int((dur - 0.4) / p)):
            q = int(b * p * SR)
            y[q:q + k] += kick[:min(k, n - q)]
        st = np.stack([y, y], 1)
        st[:, 1 - ch] = 0
        path = os.path.join(tmp, name)
        with wave.open(path, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(st, -1, 1) * 32767).astype(np.int16).tobytes())
        return {"path": path, "name": name, "bpm": float(bpm), "p": p, "g0": 0.0, "n_bars": nbars,
                "key": "8A", "start": 0.0, "end": dur}

    try:
        tr = [make("a.wav", 122, 0), make("b.wav", 124, 1)]
        out = os.path.join(tmp, "mix.wav")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            starts = build_mix(tr, [0, 1], out, 16, master="off", align="off")
        info = [l.strip() for l in buf.getvalue().splitlines() if "Розтяг" in l or "Увага" in l]
        m = decode(out, SR, 2)

        def hi_peaks(sig):
            env = np.abs(sosfiltfilt(butter(4, 2500, "high", fs=SR, output="sos"), sig))
            idx, _ = find_peaks(env, height=0.3 * env.max(), distance=int(0.25 * SR))
            return idx / SR

        tl, trr = hi_peaks(m[:, 0]), hi_peaks(m[:, 1])
        o0 = starts[1]
        o1 = o0 + 16 * 4 * 60 / 123.0

        def off(f0, f1):
            A = tl[(tl >= o0 + f0 * (o1 - o0)) & (tl < o0 + f1 * (o1 - o0))]
            B = trr[(trr >= o0 + (f0 - 0.05) * (o1 - o0)) & (trr < o0 + (f1 + 0.05) * (o1 - o0))]
            d = np.array([(B[np.argmin(abs(B - x))] - x) * 1000 for x in A])
            d = d[np.abs(d) < 120]
            return float(np.median(d)) if len(d) else float("nan")

        res = [off(0.25, 0.4), off(0.45, 0.55), off(0.65, 0.8)]
        for line in info:
            print("  " + line)
        print(f"  Розбіг між треками в переході, мс: початок {res[0]:+.1f} | середина {res[1]:+.1f} | кінець {res[2]:+.1f}")
        ok = all(abs(x) < 3.0 for x in res)
        print("  РЕЗУЛЬТАТ: " + ("OK, твій ffmpeg вирівнює біти точно." if ok else
              "ПРОБЛЕМА: біти розходяться понад 3 мс. Причина в ffmpeg або розтягу темпу, а не в треках."))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--out", default="automix.mp3")
    ap.add_argument("--bars", default="16",
                    help="довжина переходу в тактах або auto (залежить від схожості бочки/басу й тональностей)")
    ap.add_argument("--max-tracks", type=int, default=12)
    ap.add_argument("--bpm-min", type=float, default=105)
    ap.add_argument("--bpm-max", type=float, default=150)
    ap.add_argument("--tolerance", type=float, default=0.3,
                    help="допустимий спад BPM між треками (0.3 = майже строго по зростанню)")
    ap.add_argument("--downbeat", choices=("house", "start", "auto", "model"), default="house",
                    help="house (за замовч.): голосування нейромережі, початку файлу й входу бочки; "
                         "start: такт від першого біта; auto: евристика; model: лише нейромережа")
    ap.add_argument("--entry", choices=("kick", "start"), default="kick",
                    help="kick (за замовч.): трек заходить так, щоб його бочка вступала на обміні басів; "
                         "start: від початку треку")
    ap.add_argument("--swap-ms", type=float, default=20.0,
                    help="швидкість обміну басами на сильній долі, мс (0 = повільний обмін за такт)")
    ap.add_argument("--shift", action="append", default=[], metavar="НАЗВА=БІТИ",
                    help='ручний зсув сильної долі, напр. --shift "Lenaa=2" (0-3 біти)')
    ap.add_argument("--order", default="",
                    help='ручний порядок: частини назв через ";", напр. --order "Losev;Grooba;Lenaa"')
    ap.add_argument("--bpm-set", action="append", default=[], metavar="НАЗВА=BPM",
                    help='вручну задати BPM треку, напр. --bpm-set "Quest=123.5"')
    ap.add_argument("--nudge", action="append", default=[], metavar="НАЗВА=мс",
                    help='посунути сітку треку, мс (+ пізніше, - раніше), напр. --nudge "Quest=-20"')
    ap.add_argument("--check", action="store_true",
                    help="створити в папці check фрагменти з клацаннями для перевірки сітки")
    ap.add_argument("--tempo", type=float, default=0.0,
                    help="увесь мікс на одному темпі (напр. 123); 0 = темп плавно зростає між треками")
    ap.add_argument("--align", choices=("off", "report", "on"), default="report",
                    help="бочки в переходах: report (за замовч., лише вимірює), off, on (виправляє автоматично)")
    ap.add_argument("--align-pair", action="append", default=[], metavar="A>B",
                    help='автопідгонка бочок лише для цього переходу, напр. --align-pair "Puncher>Eyes"')
    ap.add_argument("--delay", action="append", default=[], metavar="A>B=мс",
                    help='ручна затримка треку B у переході A>B, мс (+ пізніше), напр. --delay "Puncher>Eyes=133"')
    ap.add_argument("--master", choices=("off", "gain", "peak", "limit"), default="gain",
                    help="гучність: gain = лише --gain dB без іншої обробки (за замовч.), "
                         "peak = підсилення до піків --ceiling без лімітера, "
                         "limit = до --lufs з легким лімітером, off = без мастерингу")
    ap.add_argument("--gain", type=float, default=1.0, help="підсилення для --master gain, dB (за замовч. +1.0)")
    ap.add_argument("--lufs", type=float, default=-12.5, help="цільова гучність для --master limit, LUFS")
    ap.add_argument("--ceiling", type=float, default=-1.1, help="стеля true peak, dBTP")
    ap.add_argument("--selftest", action="store_true",
                    help="перевірити на синтетичних треках, чи ffmpeg вирівнює біти (без твоїх файлів)")
    ap.add_argument("--local", choices=("on", "off"), default="on",
                    help="on (за замовч.): сітка кожного перекриття визначається по звуку в місці переходу; "
                         "off: лише глобальна сітка треку")
    ap.add_argument("--bitrate", default="320k", help="бітрейт mp3 на виході, напр. 192k")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    BITRATE[0] = args.bitrate
    if args.selftest:
        selftest()
        return
    if not args.folder:
        ap.error("вкажи папку з треками (або --selftest)")

    files = sorted(f for f in glob.glob(os.path.join(args.folder, "*"))
                   if f.lower().endswith(EXTS))
    if len(files) < 2:
        sys.exit("У папці має бути щонайменше 2 аудіофайли.")
    if len(files) > args.max_tracks:
        print(f"Знайдено {len(files)} файлів, беру перші {args.max_tracks}.")
        files = files[:args.max_tracks]

    tracks = analyze_all(files, args.bpm_min, args.bpm_max,
                         os.path.join(args.folder, "automix_cache.json"),
                         use_model=(args.downbeat in ("model", "house")),
                         model_required=(args.downbeat == "model"))
    def pairs(items, conv):
        res = []
        for item in items:
            name, _, val = item.rpartition("=")
            res.append((name.strip(), conv(val)))
        return res

    apply_overrides(tracks, pairs(args.bpm_set, float), pairs(args.nudge, float))
    apply_shifts(tracks, pairs(args.shift, int), args.downbeat)

    if args.check:
        folder = os.path.join(args.folder, "check")
        os.makedirs(folder, exist_ok=True)
        subset = resolve_order(tracks, args.order) if args.order else range(len(tracks))
        for n, i in enumerate(subset, 1):
            t = tracks[i]
            path = write_check(t, n, folder)
            print(f"{n:2d}. {os.path.basename(path)} | {t['bpm']:.2f} BPM | з такту {(int(t['n_bars'] * 0.4) // 8) * 8}")
        print("\nПрослухай кожен файл: клацання мають точно збігатися з бочкою. "
              "Високе клацання має падати на першу долю такту (початок басової лінії/фрази).")
        return
    order = resolve_order(tracks, args.order) if args.order else best_order(tracks, args.tolerance, bool(args.tempo))

    lines = []
    for pos, ti in enumerate(order):
        t = tracks[ti]
        line = f"{pos + 1:2d}. {t['name']} | {t['bpm']:.1f} BPM | {t['key']} | {t['n_bars']} тактів"
        line += f" | сильна доля: аналіз {t.get('phi', 0):+d} біт (впевн. {t.get('conf', 0):.1f})"
        if args.tempo:
            line += f" | розтяг до {args.tempo:g}: {(args.tempo / t['bpm'] - 1) * 100:+.1f}%"
        if "phi_m" in t:
            line += f" | модель {t['phi_m']:+d} ({t['conf_m']:.0%})"
        if t.get("shift"):
            line += f", застосовано зсув {t['shift']}"
        if t.get("dbinfo"):
            line += f" | вибір долі: {t['dbinfo']}"
        kb = kick_bars(t)
        if kb:
            line += f" | бочка: такти {kb[0]}-{kb[1]}"
            if (kb[1] - kb[0] + 1) < 0.6 * t["n_bars"]:
                line += " (!) глобальна сітка збігається з бочкою лише на частині треку"
        elif "ks" in t:
            line += " | бочку по глобальній сітці не знайдено (!) сітка розходиться з музикою"
        if pos:
            prev = tracks[order[pos - 1]]
            line += f"   <- перехід: {key_label(key_cost(prev['key'], t['key']))}, {t['bpm'] - prev['bpm']:+.1f} BPM"
            sim = kick_similarity(prev, t)
            if sim is not None:
                line += f", схожість бочки/басу {sim:.2f}"
        lines.append(line)
    print("\nПорядок міксу:\n" + "\n".join(lines))

    if args.analyze_only:
        return
    pair_align = [tuple(x.split(">", 1)) for x in args.align_pair]
    delays = []
    for item in args.delay:
        pair, _, val = item.rpartition("=")
        pa, pb = pair.split(">", 1)
        delays.append((pa.strip(), pb.strip(), float(val)))
    bars_auto = str(args.bars).lower() == "auto"
    starts = build_mix(tracks, order, args.out, 16 if bars_auto else int(args.bars), args.tempo, args.align,
                       pair_align, delays, args.master, args.lufs, args.ceiling, args.gain,
                       bars_auto, args.entry, args.swap_ms, args.local == "on")
    with open(args.out + ".txt", "w", encoding="utf-8") as f:
        for s, line in zip(starts, lines):
            f.write(f"{fmt(s)}  {line}\n")
        f.write("\n--- діагностика ---\n" + "\n".join(DIAG) + "\n")
    print(f"\nГотово: {args.out} і {args.out}.txt")


if __name__ == "__main__":
    main()
