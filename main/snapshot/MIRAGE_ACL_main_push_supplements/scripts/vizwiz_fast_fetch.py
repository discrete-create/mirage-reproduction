#!/usr/bin/env python3
"""Fast targeted VizWiz-train image fetcher using HTTP Range requests via proxy 7890.

Downloads ONLY the exact sampled 3,000 VizWiz-train images directly from the official
Colorado train.zip using the ZIP Central Directory, verifying CRC-32 and Pillow integrity
for every single image. Avoids waiting 3.5 hours for the full 11.3 GB archive.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import urllib.request
import zlib

from PIL import Image

VIZWIZ_ROOT = Path("@ROOT@/data/vizwiz_vqa")
VAL_JSON = VIZWIZ_ROOT / "val/val.json"
TRAIN_JSON = VIZWIZ_ROOT / "train/train.json"
TRAIN_IMG_DIR = VIZWIZ_ROOT / "train/images"
TRAIN_ZIP_URL = "https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip"
PROXY = ""
SEED = 20261207
N_TRAIN_TOTAL = 3000  # 1,500 unanswerable + 1,500 answerable (2,400 fit + 600 calibration)


def build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))


def fetch_range(opener, url: str, start: int, end: int, retries: int = 5) -> bytes:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with opener.open(req, timeout=45) as resp:
                return resp.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def parse_remote_zip_directory(opener, url: str) -> dict[str, dict]:
    """Read ZIP EOCD + Central Directory over HTTP Range requests (supports ZIP64)."""
    req = urllib.request.Request(url, method="HEAD")
    with opener.open(req, timeout=30) as resp:
        total_size = int(resp.headers["Content-Length"])
    print(f"Remote train.zip size: {total_size:,} bytes", flush=True)

    # Fetch last 65KB for EOCD / ZIP64 EOCD locator
    tail_len = min(65536, total_size)
    tail = fetch_range(opener, url, total_size - tail_len, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise ValueError("Could not find ZIP EOCD")
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        # ZIP64 EOCD locator precedes EOCD by 20 bytes
        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if loc_pos < 0:
            raise ValueError("ZIP64 EOCD locator missing")
        z64_offset = struct.unpack_from("<Q", tail, loc_pos + 8)[0]
        z64_hdr = fetch_range(opener, url, z64_offset, z64_offset + 55)
        assert z64_hdr[:4] == b"PK\x06\x06"
        cd_size, cd_offset = struct.unpack_from("<QQ", z64_hdr, 40)

    print(f"Central Directory: offset={cd_offset:,}, size={cd_size:,} bytes", flush=True)
    cd = fetch_range(opener, url, cd_offset, cd_offset + cd_size - 1)
    entries = {}
    pos = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_method, _, _, crc32, comp_size, uncomp_size, name_len, extra_len, comment_len = struct.unpack_from(
            "<HHHIIIHHH", cd, pos + 10
        )
        local_offset = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + name_len : pos + 46 + name_len + extra_len]
        if local_offset == 0xFFFFFFFF or comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                hid, hlen = struct.unpack_from("<HH", extra, ep)
                if hid == 0x0001:
                    vals = []
                    off = ep + 4
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack_from("<Q", extra, off)[0]; off += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack_from("<Q", extra, off)[0]; off += 8
                    if local_offset == 0xFFFFFFFF:
                        local_offset = struct.unpack_from("<Q", extra, off)[0]; off += 8
                    break
                ep += 4 + hlen
        base = Path(name).name
        if base.endswith(".jpg"):
            entries[base] = {
                "name": name,
                "method": comp_method,
                "crc32": crc32,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_offset": local_offset,
            }
        pos += 46 + name_len + extra_len + comment_len
    print(f"Indexed {len(entries)} train images in remote ZIP directory.", flush=True)
    return entries


def download_entry(url: str, fname: str, info: dict, dest: Path) -> str:
    if dest.is_file() and dest.stat().st_size == info["uncomp_size"]:
        return "cached"
    opener = build_opener()
    # Fetch local header + compressed payload in a single Range request (extra 512B buffer for local header/extra)
    start = info["local_offset"]
    end = start + 30 + len(info["name"].encode("utf-8")) + 512 + info["comp_size"]
    blob = fetch_range(opener, url, start, end)
    if blob[:4] != b"PK\x03\x04":
        raise ValueError(f"Bad local header for {fname}")
    nl, el = struct.unpack_from("<HH", blob, 26)
    data_start = 30 + nl + el
    comp_bytes = blob[data_start : data_start + info["comp_size"]]
    if len(comp_bytes) < info["comp_size"]:
        # Re-fetch exact range if extra field was unusually large
        comp_bytes = fetch_range(opener, url, start + data_start, start + data_start + info["comp_size"] - 1)
    if info["method"] == 0:
        raw = comp_bytes
    elif info["method"] == 8:
        raw = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"Unsupported ZIP compression method {info['method']} for {fname}")
    if (zlib.crc32(raw) & 0xFFFFFFFF) != info["crc32"]:
        raise ValueError(f"CRC-32 mismatch for {fname}")
    # Verify PIL decodes cleanly
    with Image.open(io.BytesIO(raw)) as im:
        im.verify()
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)
    return "downloaded"


def main():
    val_rows = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    val_imgs = {r["image"] for r in val_rows}
    train_rows = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))
    # Strict zero image overlap with val
    eligible = [r for r in train_rows if r["image"] not in val_imgs]
    unans = [r for r in eligible if int(r["answerable"]) == 0]
    ans = [r for r in eligible if int(r["answerable"]) == 1]
    unans.sort(key=lambda r: hashlib.sha256(f"{SEED}:train:0:{r['image']}:{r['question']}".encode()).hexdigest())
    ans.sort(key=lambda r: hashlib.sha256(f"{SEED}:train:1:{r['image']}:{r['question']}".encode()).hexdigest())
    half = N_TRAIN_TOTAL // 2
    chosen = unans[:half] + ans[:half]
    # Split deterministically into 2,400 train + 600 calibration (1,200/1,200 train; 300/300 cal)
    for i, r in enumerate(unans[:half]):
        r["probe_split"] = "fit" if i < 1200 else "calibration"
    for i, r in enumerate(ans[:half]):
        r["probe_split"] = "fit" if i < 1200 else "calibration"

    TRAIN_IMG_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = VIZWIZ_ROOT / "train/TRAIN_PROBE_SAMPLE_3000.json"
    sample_path.write_text(json.dumps({
        "seed": SEED,
        "n_total": len(chosen),
        "n_fit": 2400,
        "n_calibration": 600,
        "rows": chosen,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    opener = build_opener()
    entries = parse_remote_zip_directory(opener, TRAIN_ZIP_URL)
    needed = [r["image"] for r in chosen]
    missing = [f for f in needed if f not in entries]
    if missing:
        raise ValueError(f"Missing {len(missing)} images from remote ZIP directory: {missing[:5]}")

    t0 = time.perf_counter()
    done, cached, downloaded = 0, 0, 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {
            pool.submit(download_entry, TRAIN_ZIP_URL, fname, entries[fname], TRAIN_IMG_DIR / fname): fname
            for fname in needed
        }
        for fut in as_completed(futs):
            status = fut.result()
            done += 1
            if status == "cached":
                cached += 1
            else:
                downloaded += 1
            if done % 250 == 0 or done == len(needed):
                print(f"VizWiz-train images: {done}/{len(needed)} (dl={downloaded}, cached={cached}, {time.perf_counter()-t0:.1f}s)", flush=True)
    print("DONE: All 3,000 VizWiz-train images verified (CRC-32 + Pillow).", flush=True)


if __name__ == "__main__":
    main()
