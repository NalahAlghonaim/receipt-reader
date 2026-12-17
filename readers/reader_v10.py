"""Reads a receipt like reader_v9, but the total is picked by a trained model with an unsure flag (v10)."""
import json
import re
from decimal import Decimal
from pathlib import Path

import joblib
import numpy as np
from ocrmac import ocrmac
from PIL import ImageOps

import reader_v9

MODELS = Path(__file__).resolve().parent.parent / "models"
MODEL = joblib.load(MODELS / "total_picker.joblib")
SETTINGS = json.loads((MODELS / "total_picker.json").read_text(encoding="utf-8"))
FEATURES = SETTINGS["features"]
THRESHOLD = SETTINGS["threshold"]

TOTAL_START = r"^\W*(total|grand total|net total|total due|الاجمالي|اجمالي|الصافي|المجموع)"
VAT_WORDS = ["vat", "tax", "ضريبه"]


def group_rows(results):
    words = sorted(results, key=lambda r: r[2][1] + r[2][3] / 2, reverse=True)
    rows = []
    for text, confidence, (x, y, w, h) in words:
        middle = y + h / 2
        if rows and abs(rows[-1]["middle"] - middle) < h / 2:
            rows[-1]["words"].append((x, text))
            rows[-1]["height"] = max(rows[-1]["height"], h)
        else:
            rows.append({"middle": middle, "words": [(x, text)], "height": h})
    for row in rows:
        row["text"] = "  ".join(text for x, text in sorted(row["words"]))
        row["top"] = 1 - row["middle"]
    return rows


def amounts_in(line):
    line = re.sub(r"\.{2,}", ".", line)
    line = re.sub(r"\d+(?:\.\d+)?-(?!\d)", " ", line)
    line = re.sub(r"(?<=\d)،(?=\d)", ".", line)
    line = re.sub(r"(?<=\d) ?\. ?(?=\d)", ".", line)
    return [Decimal(a) for a in re.findall(r"\d+\.\d{1,3}\b", line)]


def has_any(low, words):
    return any(word in low for word in words)


def candidates(rows, lines):
    found = []
    for number, line in enumerate(lines):
        values = [(value, 0) for value in amounts_in(line)]
        low = line.lower()
        if not values and has_any(low, reader_v9.TOTAL_WORDS) and number + 1 < len(lines):
            if re.fullmatch(reader_v9.JUST_A_NUMBER, lines[number + 1].lower()):
                values = [(value, 1) for value in amounts_in(lines[number + 1])]
        if not values and has_any(low, reader_v9.TOTAL_WORDS):
            whole = re.findall(r"\b\d{1,4}\b", line)
            values = [(Decimal(whole[-1]), 0)] if whole else []
        found += [{"row": number, "amount": v, "from_next_line": n} for v, n in values if v > 0]
    return found


def features(results, v9_total):
    rows = group_rows(results)
    lines = [reader_v9.normal(row["text"]) for row in rows]
    found = candidates(rows, lines)
    if not found:
        return []
    heights = sorted(row["height"] for row in rows)
    median_height = heights[len(heights) // 2] or 1
    amounts = [c["amount"] for c in found]
    ranked = sorted(set(amounts), reverse=True)
    total_rows = [n for n, line in enumerate(lines) if has_any(line.lower(), reader_v9.TOTAL_WORDS)]
    table = []
    for c in found:
        row, low = rows[c["row"]], lines[c["row"]].lower()
        table.append({
            "position": row["top"],
            "row_height": row["height"] / median_height,
            "bottom_third": int(row["top"] > 2 / 3),
            "total_word": int(has_any(low, reader_v9.TOTAL_WORDS)),
            "paid_word": int(has_any(low, reader_v9.PAID_WORDS + ["cash", "card", "visa", "tendered"])),
            "not_total_word": int(has_any(low, reader_v9.NOT_TOTAL + reader_v9.TOTAL_SKIP)),
            "subtotal_word": int(bool(re.search(reader_v9.SUBTOTAL, low))),
            "vat_word": int(has_any(low, VAT_WORDS)),
            "starts_with_total": int(bool(re.search(TOTAL_START, low))),
            "from_next_line": c["from_next_line"],
            "amount_rank": ranked.index(c["amount"]) + 1,
            "share_of_max": float(c["amount"] / ranked[0]),
            "is_biggest": int(c["amount"] == ranked[0]),
            "times_seen": amounts.count(c["amount"]),
            "decimals": len(str(c["amount"]).split(".")[1]) if "." in str(c["amount"]) else 0,
            "currency_sign": int(reader_v9.find_currency(low) is not None),
            "rows_to_total_word": min((abs(c["row"] - n) for n in total_rows), default=99),
            "is_v9_choice": int(v9_total is not None and c["amount"] == v9_total),
            "amount": c["amount"],
        })
    return table


def pick_total(results, v9_total):
    table = features(results, v9_total)
    if not table:
        return None, 0.0
    grid = np.array([[row[name] for name in FEATURES] for row in table], dtype=float)
    probability = MODEL.predict_proba(grid)[:, 1]
    best = int(np.argmax(probability))
    return table[best]["amount"], float(probability[best])


def read_results(results):
    found = reader_v9.read_results(results)
    amount, confidence = pick_total(results, found["total"])
    unsure = confidence < THRESHOLD
    found["total"] = None if unsure else amount
    found["total_confidence"] = confidence
    found["total_unsure"] = unsure
    return found


def read_receipt(image):
    image = ImageOps.exif_transpose(image)
    results = ocrmac.OCR(reader_v9.prepare(image), language_preference=["ar-SA", "en-US"]).recognize()
    return read_results(results)
