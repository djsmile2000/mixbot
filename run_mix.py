"""
Запуск міксу в GitHub Actions: скачує треки з Telegram, запускає automix, шле мікс і треклист.
Викликається з .github/workflows/mix.yml. Налаштування беруться зі змінних середовища.
"""
import asyncio
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from telethon import TelegramClient

import mixcore as mc

TOKEN = os.environ["BOT_TOKEN"]
CHAT = int(os.environ["CHAT_ID"])
TRACKS = json.loads(os.environ["TRACKS"])
KEEP = os.environ.get("KEEP") == "1"
BITRATE = os.environ.get("BITRATE", "320k")
MAX_TRACKS = int(os.environ.get("MAX_TRACKS", "24"))
MAX_SEND_MB = float(os.environ.get("MAX_SEND_MB", "1900"))
JOB_TIMEOUT_MIN = float(os.environ.get("JOB_TIMEOUT_MIN", "320"))
ROOT = Path(os.environ.get("WORK_DIR", "work")).resolve()


def api(method, **params):
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{TOKEN}/{method}", data=data)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return json.load(e)
        except Exception:
            return {"ok": False, "description": str(e)}


def fetch_bot_api(file_id: str, dest: Path) -> str:
    """Скачує через Bot API (до 20 МБ). Повертає '' або текст помилки."""
    r = api("getFile", file_id=file_id)
    if not r.get("ok"):
        return r.get("description", "getFile failed")
    url = f"https://api.telegram.org/file/bot{TOKEN}/{r['result']['file_path']}"
    with urllib.request.urlopen(url, timeout=300) as resp, open(dest, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    return ""


async def fetch_track(client, tr: dict, dest: Path):
    err = fetch_bot_api(tr["file_id"], dest)
    if not err:
        return
    if "too big" not in err.lower():
        raise RuntimeError(err)
    # понад 20 МБ: беремо повідомлення з файлом через MTProto (до 2 ГБ)
    msg = await client.get_messages(CHAT, ids=tr["msg_id"])
    if not msg or not msg.media:
        raise RuntimeError("не знайшов повідомлення з великим файлом")
    await client.download_media(msg, file=str(dest))


async def main():
    client = TelegramClient(str(ROOT / "bot"), int(os.environ["TG_API_ID"]), os.environ["TG_API_HASH"])
    ROOT.mkdir(parents=True, exist_ok=True)
    await client.start(bot_token=TOKEN)
    status = await client.send_message(CHAT, f"⏳ Скачую треки: {len(TRACKS)}...")

    async def say(text):
        try:
            await client.edit_message(CHAT, status, text)
        except Exception:
            pass

    async def fail(text):
        await client.send_message(CHAT, "❌ " + text[-3500:])
        await client.disconnect()
        sys.exit(1)

    sess = mc.Session(root=ROOT / "session")
    sess.keep_order = KEEP
    for i, tr in enumerate(TRACKS, 1):
        path = sess.new_path(tr["name"], tr["ext"])
        try:
            await fetch_track(client, tr, path)
        except Exception as e:
            await fail(f"Не вдалося скачати «{tr['name']}»: {e}")
        sess.tracks.append(mc.Track(path=path, label=path.stem, size=path.stat().st_size, order=tr["msg_id"]))
        await say(f"⏳ Скачано {i}/{len(TRACKS)}")

    out_path = sess.root / "mix.mp3"
    cmd = mc.build_command(sess, out_path, BITRATE, max(MAX_TRACKS, 12))
    last = {"t": 0.0, "text": ""}

    async def on_line(line):
        prog = mc.parse_progress(line)
        if not prog:
            return
        text = f"⏳ {int(prog[0] * 100)}% — {prog[1]}"
        if text == last["text"] or time.time() - last["t"] < 15:
            return
        last.update(t=time.time(), text=text)
        await say(text)

    rc, tail = await mc.run_automix(cmd, on_line, JOB_TIMEOUT_MIN * 60)
    if rc != 0 or not out_path.exists():
        hint = "\nНе вистачило пам'яті." if rc == -9 else ("\nПеревищено ліміт часу." if rc == -999 else "")
        log_text = "\n".join(tail)
        print("automix failed, rc =", rc)
        print(log_text)
        await fail(f"Не вдалося зробити мікс (код {rc}).{hint}\n\n{log_text[-2500:]}")

    txt_path = Path(str(out_path) + ".txt")
    short, full = ("", "")
    if txt_path.exists():
        short, full = mc.clean_tracklist(txt_path.read_text(encoding="utf-8"))
    await say("✅ Мікс готовий, надсилаю.")
    if short:
        text = "Треклист:\n" + short
        while text:
            cut = text.rfind("\n", 0, 3800) if len(text) > 3800 else len(text)
            cut = cut if cut > 0 else min(3800, len(text))
            await client.send_message(CHAT, text[:cut])
            text = text[cut:].lstrip("\n")

    parts = mc.split_audio(mc.ffmpeg_exe(), out_path, sess.root / "parts", MAX_SEND_MB, mc.bitrate_kbps(BITRATE))
    for i, p in enumerate(parts, 1):
        cap = "Автомікс" if len(parts) == 1 else f"Автомікс, частина {i}/{len(parts)}"
        send_path = p
        if len(parts) > 1:
            send_path = p.with_name(f"mix_part{i}.mp3")
            p.rename(send_path)
        await client.send_file(CHAT, str(send_path), caption=cap, supports_streaming=True, part_size_kb=512)
    if full:
        tl = sess.root / "tracklist.txt"
        tl.write_text(full, encoding="utf-8")
        await client.send_file(CHAT, str(tl), caption="Повний треклист і діагностика")
    await say("✅ Готово")
    await client.disconnect()


asyncio.run(main())
