"""Reads the shop, date, total, VAT and currency from a receipt image (final rules, v5)."""
import re
from datetime import date as Date
from decimal import Decimal

from ocrmac import ocrmac
from PIL import Image, ImageFilter, ImageOps

FIELDS = ["shop", "date", "total", "vat", "currency"]
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
ARABIC_LETTERS = str.maketrans("أإآىة", "ااايه")
CURRENCIES = {"SAR": ["sar", "ريال", "ر.س"], "GBP": ["gbp", "£"], "USD": ["usd", "$"]}
SUBTOTAL = r"sub\s*-?\s*total|الفرعي"
TOTAL_WORDS = ["total", "amount due", "balance due", "to pay",
               "المجموع", "اجمالي", "صافي", "المطلوب", "المبلغ المستحق",
               "جمال", "قيمه الفاتوره", "الحساب"]
PAID_WORDS = ["المدفوع", "مدفوع", "كارت", "نقد"]
NOT_TOTAL = ["توفير", "خصم", "استقطاع", "المتبقي", "الباقي", "رقم"]
SHOP_SKIP = ["رقم", "تاريخ", "فاتوره", "دليفري", "ديلفري", "الصنف", "السعر", "الكميه",
             "القيمه", "مبيعات", "نقدي", "الاسم", "العميل", "الكاشير", "الوقت", "بيان"]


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


def normal(line):
    return clean(line).translate(ARABIC_LETTERS)


def clean_name(text):
    return " ".join(re.sub(r"[\d\W_]+", " ", clean(text)).split())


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


def find_currency(text):
    for code, signs in CURRENCIES.items():
        if any(sign in text for sign in signs):
            return code
    return None


def find_date(text):
    match = re.search(r"\b(\d{1,4})[/.-](\d{1,2})[/.-](\d{1,4})\b", text)
    if not match:
        return None
    first, month, last = match[1], match[2], match[3]
    if len(first) == 4:
        year, day = first, last
    elif len(last) == 4:
        year, day = last, first
    else:
        return None
    try:
        found = Date(int(year), int(month), int(day))
    except ValueError:
        return None
    if found.year < 2000 or found > Date.today():
        return None
    return found.isoformat()


def looks_like_shop(text):
    low = normal(text).lower()
    if ":" in text or any(word in low for word in SHOP_SKIP):
        return False
    return len(clean_name(text).replace(" ", "")) >= 4


def find_shop(results, lines):
    top = [r for r in results if r[2][1] > 0.5 and looks_like_shop(r[0])]
    if not top:
        return None
    highest = max(top, key=lambda r: r[2][1] + r[2][3])
    tallest = max(top, key=lambda r: r[2][3])
    pick = tallest if tallest[2][3] >= 1.3 * highest[2][3] else highest
    for line in lines:
        if pick[0] in line:
            return clean_name(line)
    return clean_name(pick[0])


def total_amount(line):
    line = re.sub(r"\.{2,}", ".", line)
    line = re.sub(r"\d+(?:\.\d+)?-(?!\d)", " ", line)
    decimals = re.findall(r"\d+\.\d{2}", line)
    if decimals:
        value = Decimal(decimals[-1])
    else:
        whole = re.findall(r"\b\d{1,6}\b", line)
        value = Decimal(whole[-1]) if whole else None
    return value if value is not None and value > 0 else None


def candidates(lines, words, skip):
    found = []
    for number, line in enumerate(lines):
        low = line.lower()
        if re.search(SUBTOTAL, low) or any(word in low for word in skip):
            continue
        if any(word in low for word in words):
            value = total_amount(line)
            if value is not None:
                found.append((number, value))
    return found


def plausible(lines, number, total, vat):
    above = all_amounts(lines[:number])
    return not ((above and total < max(above)) or (vat is not None and vat >= total))


def find_total(lines, vat):
    first_choice = candidates(lines, TOTAL_WORDS, NOT_TOTAL + ["قبل"])
    second_choice = candidates(lines, PAID_WORDS + ["قبل"], NOT_TOTAL)
    for group in (first_choice, second_choice):
        for number, total in reversed(group):
            if plausible(lines, number, total, vat):
                return total
    return None


def read_receipt(image):
    image = ImageOps.exif_transpose(image)
    results = ocrmac.OCR(prepare(image), language_preference=["ar-SA", "en-US"]).recognize()
    lines = group_lines(results)
    if not lines:
        return dict.fromkeys(FIELDS)
    normal_lines = [normal(line) for line in lines]
    text = " ".join(normal_lines).lower()
    vat = find_amount(normal_lines, ["vat", "ضريبه"], skip=["total", "incl", "due", "المجموع", "اجمالي"])
    return {"shop": find_shop(results, lines), "date": find_date(text),
            "total": find_total(normal_lines, vat), "vat": vat, "currency": find_currency(text)}
