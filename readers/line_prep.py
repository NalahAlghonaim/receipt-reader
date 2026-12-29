import math
import re
from datetime import date as Date
from decimal import Decimal

from Foundation import (NSCalendar, NSCalendarIdentifierGregorian, NSCalendarIdentifierIslamicUmmAlQura,
                        NSDateComponents)

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬،", "01234567890123456789.,,")
ARABIC_LETTERS = str.maketrans("أإآٱىةؤئ", "اااايهوي")
MARKS = re.compile("[ـً-ٰٟۖ-ۭ]")
ARABIC = re.compile("[؀-ۿ]")
LATIN = re.compile("[A-Za-z]")
ANGLES = [a / 2 for a in range(-12, 13)]
HIJRI = NSCalendar.calendarWithIdentifier_(NSCalendarIdentifierIslamicUmmAlQura)
GREGORIAN = NSCalendar.calendarWithIdentifier_(NSCalendarIdentifierGregorian)
DAY_PARTS = 4 | 8 | 16

FACT_NAMES = ["position", "height", "left", "right", "width", "words", "chars", "digit_share",
              "arabic_share", "latin_share", "upper_share", "amounts", "has_date", "amount_rank",
              "share_of_max", "times_seen", "line_number", "lines"]


def digits(text):
    return text.translate(ARABIC_DIGITS)


def clean_text(text):
    text = MARKS.sub("", digits(text)).translate(ARABIC_LETTERS).lower()
    text = re.sub(r"[‐‑‒–—―]", "-", text)
    text = re.sub(r"\d", "0", text)
    return " ".join(text.split())


def amounts_in(text):
    text = digits(text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"(?<=\d), ?(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d) (?=\d{3}\.\d)", "", text)
    text = re.sub(r"(?<=\d) ?[.,] ?(?=\d)", ".", text)
    found = [Decimal(a) for a in re.findall(r"(?<![\d.])\d+\.\d{1,3}(?![\d.])", text)]
    if found:
        return found
    text = re.sub(r"\d{1,4}[/:-]\d{1,2}([/:-]\d{1,4})*", " ", text)
    return [Decimal(a) for a in re.findall(r"(?<![\d.#])\d{1,5}(?![\d.%])", text) if int(a) > 0]


def hijri_to_gregorian(year, month, day):
    parts = NSDateComponents.alloc().init()
    parts.setYear_(year)
    parts.setMonth_(month)
    parts.setDay_(day)
    moment = HIJRI.dateFromComponents_(parts)
    back = HIJRI.components_fromDate_(DAY_PARTS, moment)
    if (back.year(), back.month(), back.day()) != (year, month, day):
        raise ValueError("no such Hijri day")
    found = GREGORIAN.components_fromDate_(DAY_PARTS, moment)
    return Date(found.year(), found.month(), found.day())


def read_dates(text):
    found = []
    text = re.sub(r"(\d{1,2}:\s?\d{2}:\s?\d{2})(?=\d)", r"\1 ", digits(text))
    for a, _, b, c in re.findall(r"(?<!\d)(\d{1,4})([/.-])(\d{1,2})\2(\d{2,4})(?!\d)", text):
        if len(a) == 4:
            year, month, day = a, b, c
        else:
            year, month, day = c, b, a
        if len(year) == 2:
            year = "20" + year
        year = int(year)
        for m, d in ((month, day), (day, month)):
            try:
                if 1300 <= year <= 1600:
                    hijri = f"{year:04d}-{int(m):02d}-{int(d):02d}"
                    found.append((hijri_to_gregorian(year, int(m), int(d)).isoformat(), hijri))
                elif year >= 1900:
                    found.append((Date(year, int(m), int(d)).isoformat(), None))
                break
            except ValueError:
                pass
    return found


def dates_in(text):
    return [gregorian for gregorian, _ in read_dates(text)]


def hijri_dates_in(text):
    return [hijri for _, hijri in read_dates(text) if hijri]


def tilt(results):
    centres = [(x + w / 2, y + h / 2, h) for _, _, (x, y, w, h) in results]
    if len(centres) < 4:
        return 0.0
    def rows_at(angle):
        slope = math.tan(math.radians(angle))
        ys = sorted((cy - slope * cx, h) for cx, cy, h in centres)
        return 1 + sum(1 for (a, h), (b, _) in zip(ys, ys[1:]) if b - a > h / 2)
    return min(ANGLES, key=lambda a: (rows_at(a), abs(a)))


def group_rows(results, straighten=True):
    slope = math.tan(math.radians(tilt(results))) if straighten else 0.0
    words = sorted(results, key=lambda r: r[2][1] + r[2][3] / 2 - slope * (r[2][0] + r[2][2] / 2), reverse=True)
    rows = []
    for text, confidence, (x, y, w, h) in words:
        middle = y + h / 2 - slope * (x + w / 2)
        if rows and abs(rows[-1]["middle"] - middle) < h / 2:
            row = rows[-1]
            row["words"].append((x, text))
            row["height"] = max(row["height"], h)
            row["left"] = min(row["left"], x)
            row["right"] = max(row["right"], x + w)
        else:
            rows.append({"middle": middle, "words": [(x, text)], "height": h, "left": x, "right": x + w})
    for row in rows:
        row["text"] = "  ".join(text for x, text in sorted(row["words"]))
        row["top"] = 1 - row["middle"]
    return rows


def line_facts(rows):
    heights = sorted(row["height"] for row in rows)
    median_height = heights[len(heights) // 2] or 1
    biggest = [max(amounts_in(row["text"]), default=None) for row in rows]
    receipt_amounts = [a for row in rows for a in amounts_in(row["text"])]
    ranked = sorted(set(receipt_amounts), reverse=True)
    facts = []
    for number, (row, top_amount) in enumerate(zip(rows, biggest)):
        text = row["text"]
        chars = max(len(text), 1)
        facts.append([
            row["top"], row["height"] / median_height, row["left"], row["right"], row["right"] - row["left"],
            len(row["words"]), len(text), sum(c.isdigit() for c in text) / chars,
            len(ARABIC.findall(text)) / chars, len(LATIN.findall(text)) / chars,
            sum(c.isupper() for c in text) / chars, len(amounts_in(text)),
            int(bool(dates_in(text))),
            ranked.index(top_amount) + 1 if top_amount is not None else 0,
            float(top_amount / ranked[0]) if top_amount is not None and ranked[0] else 0,
            receipt_amounts.count(top_amount) if top_amount is not None else 0,
            number / len(rows), len(rows),
        ])
    return facts


def shop_name(text):
    return " ".join(re.sub(r"[\d\W_]+", " ", digits(text)).split())


def line_value(field, text):
    if field == "shop":
        return shop_name(text) or None
    if field == "date":
        found = dates_in(text)
        return found[0] if found else None
    found = amounts_in(text)
    return max(found) if found else None


def heading_above(rows, n, reach=6):
    numbered = [(x, text) for x, text in sorted(rows[n]["words"]) if re.search(r"\d", text)]
    if not numbered:
        return ""
    x = numbered[-1][0]
    for m in range(n - 1, max(n - 1 - reach, -1), -1):
        words = [(abs(wx - x), text) for wx, text in rows[m]["words"]
                 if re.search(r"[^\W\d_]", text) and not re.search(r"\d", text)]
        if words:
            return min(words)[1]
    return ""


def describe(results):
    rows = group_rows(results)
    lines = []
    for n, (row, facts) in enumerate(zip(rows, line_facts(rows))):
        before = rows[n - 1]["text"] if n > 0 else ""
        after = rows[n + 1]["text"] if n + 1 < len(rows) else ""
        lines.append({"text": row["text"], "shape": clean_text(row["text"]),
                      "context": clean_text(before) + " | " + clean_text(after),
                      "heading": clean_text(heading_above(rows, n)), "facts": facts})
    return lines
