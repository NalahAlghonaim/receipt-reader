"""Reads the shop, date, total, VAT and currency from a receipt image."""
import re
from datetime import date as Date, timedelta
from decimal import Decimal

from ocrmac import ocrmac
from PIL import Image, ImageFilter, ImageOps

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
CURRENCIES = {"SAR": ["sar", "ريال", "ر.س"], "GBP": ["gbp", "£"], "USD": ["usd", "$"]}
SUBTOTAL = r"sub\s*-?\s*total|الفرعي"
TOTAL_WORDS = ["total", "amount due", "balance due", "to pay",
               "المجموع", "الإجمالي", "الاجمالي", "المبلغ المستحق"]


def prepare(image, width=3000):
    image = ImageOps.grayscale(image)
    if image.width < width:
        scale = width / image.width
        image = image.resize((width, round(image.height * scale)), Image.LANCZOS)
    image = ImageOps.autocontrast(image)
    return image.filter(ImageFilter.UnsharpMask(radius=2, percent=150))


def group_lines(results):
    words = sorted(results, key=lambda r: r[2][1] + r[2][3] / 2, reverse=True)
    rows = []
    for text, confidence, (x, y, w, h) in words:
        middle = y + h / 2
        if rows and abs(rows[-1]["middle"] - middle) < h / 2:
            rows[-1]["words"].append((x, text))
        else:
            rows.append({"middle": middle, "words": [(x, text)]})
    return ["  ".join(text for x, text in sorted(row["words"])) for row in rows]


def clean(line):
    line = line.translate(ARABIC_DIGITS)
    line = re.sub(r"(?<=\d),(?=\d{3}\b)", "", line)
    line = re.sub(r"(?<=\d),(?=\d)", ".", line)
    return line


def amount(line):
    found = re.findall(r"\d+\.\d{2}", line)
    return Decimal(found[-1]) if found else None


def all_amounts(lines):
    return [Decimal(a) for line in lines for a in re.findall(r"\d+\.\d{2}", line)]


def find_amount(lines, words, skip=()):
    for line in lines:
        low = line.lower()
        if any(word in low for word in words) and not any(s in low for s in skip):
            return amount(line)
    return None


def find_total(lines):
    for line in lines:
        low = line.lower()
        if re.search(SUBTOTAL, low):
            continue
        if any(word in low for word in TOTAL_WORDS):
            return amount(line)
    return None


def find_currency(text):
    for code, signs in CURRENCIES.items():
        if any(sign in text for sign in signs):
            return code
    return None


def find_date(text):
    match = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text)
    if match:
        day, month, year = match[1], match[2], match[3]
    else:
        match = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
        if not match:
            return None
        year, month, day = match[1], match[2], match[3]
    try:
        found = Date(int(year), int(month), int(day))
    except ValueError:
        return None
    if found.year < 2000 or found > Date.today() + timedelta(days=1):
        return None
    return found.isoformat()


def parse(lines):
    lines = [clean(line) for line in lines]
    text = " ".join(lines).lower()
    total = find_total(lines)
    vat = find_amount(lines, ["vat", "ضريبة"], skip=["total", "incl", "due", "المجموع", "الإجمالي"])
    if total is not None and (total < max(all_amounts(lines)) or (vat is not None and vat >= total)):
        total = None
    return {"shop": lines[0], "date": find_date(text), "total": total, "vat": vat,
            "currency": find_currency(text)}


def read_receipt(image):
    results = ocrmac.OCR(prepare(image), language_preference=["ar-SA", "en-US"]).recognize()
    lines = group_lines(results)
    if not lines:
        return {"shop": None, "date": None, "total": None, "vat": None, "currency": None}
    return parse(lines)
