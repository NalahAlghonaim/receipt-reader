"""Reads the synthetic Saudi receipt photos from Bayanat on Hugging Face, runs Apple Vision and keeps only the text and answers."""
import io
import json
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from ocrmac import ocrmac
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "readers"))
import reader_v9

REPO = "datasets/Bayanat-Labs/saudi-einvoice-synth/data/pages"
OUT = ROOT / "data" / "bayanat"
FIELDS = {"custom:trade_name": "shop", "BT-27": "shop", "BT-2": "date", "BT-112": "total", "BT-110": "vat"}


def wanted(row, variant):
    return row["layout"].startswith("receipt") and row["variant"] == variant and row["doc_type"] == "simplified_tax_invoice"


def phrases(words, width, height):
    groups = {}
    for word in sorted(words, key=lambda w: w["reading_order"]):
        if not word["text"].strip():
            continue
        x0, y0, x1, y1 = word["bbox"]
        middle = (y0 + y1) / 2
        key = (word["entity_id"], round(middle / max(y1 - y0, 1)))
        group = groups.setdefault(key, {"text": [], "box": [x0, y0, x1, y1]})
        group["text"].append(word["text"])
        group["box"] = [min(group["box"][0], x0), min(group["box"][1], y0), max(group["box"][2], x1), max(group["box"][3], y1)]
    return [[" ".join(g["text"]), 1.0, [g["box"][0] / width, 1 - g["box"][3] / height,
                                        (g["box"][2] - g["box"][0]) / width, (g["box"][3] - g["box"][1]) / height]]
            for g in groups.values()]


def main(split, limit, words=False):
    fs = HfFileSystem()
    (OUT / "ocr").mkdir(parents=True, exist_ok=True)
    answers_file = OUT / "answers.jsonl"
    done = {json.loads(line)["id"] for line in answers_file.open(encoding="utf-8")} if answers_file.exists() else set()
    finished_file = OUT / f"files_done_{split}{'_words' if words else ''}.txt"
    finished = set(finished_file.read_text().split()) if finished_file.exists() else set()
    files = [path for path in sorted(fs.glob(f"{REPO}/{split}/*.parquet")) if path not in finished]
    random.Random(42).shuffle(files)
    count, start = len([d for d in done if d.startswith(split)]), time.time()
    for path in files:
        if limit and count >= limit:
            break
        parquet = pq.ParquetFile(fs.open(path, "rb"))
        small = parquet.read(columns=["id", "variant", "layout", "doc_type"]).to_pylist()
        keep = {row["id"] for row in small if wanted(row, "clean" if words else "photo") and f"{split}/{row['id']}" not in done}
        if not keep:
            with finished_file.open("a") as out:
                out.write(path + "\n")
            continue
        first = 0
        for group in range(parquet.metadata.num_row_groups):
            size = parquet.metadata.row_group(group).num_rows
            if any(small[i]["id"] in keep for i in range(first, first + size)):
                columns = ["id", "record_id", "template_family", "width", "height", "fields"]
                columns += ["words"] if words else ["image"]
                for row in parquet.read_row_group(group, columns=columns).to_pylist():
                    if row["id"] not in keep or (limit and count >= limit):
                        continue
                    if words:
                        results = phrases(row["words"], row["width"], row["height"])
                    else:
                        photo = Image.open(io.BytesIO(row["image"]["bytes"]))
                        found = ocrmac.OCR(reader_v9.prepare(photo), language_preference=["ar-SA", "en-US"]).recognize()
                        results = [[text, confidence, list(box)] for text, confidence, box in found]
                    (OUT / "ocr" / f"{row['id']}.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
                    answer = {"shop": [], "date": [], "total": [], "vat": []}
                    for field in row["fields"]:
                        if field["role"] == "value" and field["field_id"] in FIELDS:
                            answer[FIELDS[field["field_id"]]].append(field["text_raw"] if FIELDS[field["field_id"]] == "shop" else field["value_norm"])
                    with answers_file.open("a", encoding="utf-8") as out:
                        out.write(json.dumps({"id": f"{split}/{row['id']}", "record_id": row["record_id"],
                                              "template_family": row["template_family"], "answers": answer,
                                              "text_from": "words" if words else "vision"},
                                             ensure_ascii=False) + "\n")
                    count += 1
                    if count % 50 == 0:
                        print(split, count, f"{(time.time() - start) / 50:.2f}s each", flush=True)
                        start = time.time()
            first += size
        if not (limit and count >= limit):
            with finished_file.open("a") as out:
                out.write(path + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None, "--words" in sys.argv)
