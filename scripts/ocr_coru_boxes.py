"""Streams the CORU receipt photos with field boxes from Hugging Face, runs Apple Vision and keeps only the text."""
import io
import json
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import get_token
from ocrmac import ocrmac
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "readers"))
import reader_v9

BASE = "https://huggingface.co/datasets/abdoelsayed/CORU/resolve/main/Receipt/"
OUT = ROOT / "data" / "coru" / "boxes"
SESSION = requests.Session()
if get_token():
    SESSION.headers["Authorization"] = f"Bearer {get_token()}"


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        first = SESSION.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        self.url, self.size, self.pos = first.url, int(first.headers["Content-Range"].split("/")[1]), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else n
        data = fetch(self.url, self.pos, min(self.pos + n, self.size) - 1) if n and self.pos < self.size else b""
        self.pos += len(data)
        return data


def fetch(url, start, end):
    for attempt in range(6):
        try:
            answer = SESSION.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            answer.raise_for_status()
            return answer.content
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not read {url} {start}")


def photo_bytes(url, info):
    blob = fetch(url, info.header_offset, info.header_offset + 30 + 1024 + info.compress_size)
    name_length = int.from_bytes(blob[26:28], "little")
    extra_length = int.from_bytes(blob[28:30], "little")
    data = blob[30 + name_length + extra_length:30 + name_length + extra_length + info.compress_size]
    return zlib.decompress(data, -15) if info.compress_type == zipfile.ZIP_DEFLATED else data


def upright(photo, width, height):
    turned = ImageOps.exif_transpose(photo)
    for candidate in (photo, turned):
        if candidate.size == (width, height):
            return candidate
    for candidate in (turned, photo):
        if abs(candidate.width / candidate.height - width / height) < 0.02:
            return candidate
    return None


def main(splits, limit):
    skip = set(json.loads((ROOT / "data" / "coru" / "qa.json").read_text(encoding="utf-8")))
    (OUT / "ocr").mkdir(parents=True, exist_ok=True)
    for split in splits:
        labels_file = OUT / f"{split}.json"
        if not labels_file.exists():
            labels_file.write_text(SESSION.get(BASE + f"{split}.json", timeout=300).text, encoding="utf-8")
        labels = json.loads(labels_file.read_text(encoding="utf-8"))
        sizes = {image["file_name"]: (image["width"], image["height"]) for image in labels["images"]}
        archive = RemoteZip(BASE + f"{split}.zip")
        photos = []
        for info in zipfile.ZipFile(archive).infolist():
            name = info.filename.rsplit("/", 1)[-1]
            if name in sizes and name[:-4] not in skip and not (OUT / "ocr" / f"{name[:-4]}.json").exists():
                photos.append(info)
        photos = photos[:limit]
        print(split, len(photos), "photos to read", flush=True)
        start = time.time()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for number, (info, data) in enumerate(zip(photos, pool.map(lambda i: photo_bytes(archive.url, i), photos)), 1):
                name = info.filename.rsplit("/", 1)[-1]
                try:
                    photo = upright(Image.open(io.BytesIO(data)), *sizes[name])
                except Exception:
                    photo = None
                if photo is None:
                    continue
                began = time.time()
                found = ocrmac.OCR(reader_v9.prepare(photo), language_preference=["ar-SA", "en-US"]).recognize()
                if "--verbose" in sys.argv:
                    print(name[:8], photo.size, f"{time.time() - began:.1f}s", flush=True)
                results = [[text, confidence, list(box)] for text, confidence, box in found]
                (OUT / "ocr" / f"{name[:-4]}.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
                if number % 50 == 0:
                    print(split, number, f"{(time.time() - start) / number:.2f}s each", flush=True)


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None)
