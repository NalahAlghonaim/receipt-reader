"""Reads the shop, date, total, VAT and currency from a receipt image (rules tuned on CORU, v9)."""
import re
from datetime import date as Date
from decimal import Decimal

from ocrmac import ocrmac
from PIL import Image, ImageFilter, ImageOps

FIELDS = ["shop", "date", "total", "vat", "currency"]
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
ARABIC_LETTERS = str.maketrans("أإآىة", "ااايه")
SUBTOTAL = r"sub\s*-?\s*total|الفرعي"

TOTAL_WORDS = ["total", "amount due", "balance due", "to pay",
               "المجموع", "اجمالي", "صافي", "المطلوب", "المبلغ المستحق",
               "جمال", "قيمه الفاتوره", "الحساب", "amount due", "anount", "due"]
PAID_WORDS = ["المدفوع", "مدفوع", "كارت", "نقد"]
NOT_TOTAL = ["توفير", "خصم", "استقطاع", "المتبقي", "الباقي", "رقم"]
TOTAL_SKIP = ["tendered", "change", "item", "itens", "qty", "without", "excl", "saving",
              "discount", "vat", "tax", "points", "thout", "ميات", "disc"]
CLEAR_TOTAL = r"^\W*(total|grand total|net total|total due|الاجمالي|الصافي)\s*:"
JUST_A_NUMBER = r"[^\w]*(egp|le|l\.e)?\s*[\d.,\s]+\s*(egp|le|l\.e|ج\.م)?[^\w]*"

VAT_FIRST = ["vat", "ضريبه", "مضافه"]
VAT_SKIP = ["no", "number", "reg", "id", "card", "file", "invoice", "#", "رقم", "without", "excl", "exc1",
            "exo1", "taxable", "قبل", "شامل", "type", "amt exc"]

SHORT_DATE = r"(?<![\d/.-])(\d{1,2})[/.-](\d{1,2})[/.-](\d{2})(?!\d|[.-]\d|/\d(?!\d:))"

CURRENCY_SIGNS = {"EGP": [r"egp", r"(?<![a-z])l\.? ?e\.?(?![a-z])", r"e£", r"ج\.? ?م", r"جنيه", r"egyptian pound"],
                  "SAR": [r"sar", r"ريال", r"ر\.س"], "GBP": [r"gbp", r"£"], "USD": [r"usd", r"\$"]}

SHOP_SKIP = ["رقم", "تاريخ", "فاتوره", "دليفري", "ديلفري", "الصنف", "السعر", "الكميه",
             "القيمه", "مبيعات", "نقدي", "الاسم", "العميل", "الكاشير", "الوقت", "بيان"]
HEADINGS = ["receipt", "invoice", "copy", "description", "amount", "total", "welcome", "order", "customer",
            "cashier", "date", "item", "qty", "price", "thank", "place your", "please", "table", "guest",
            "ايصال", "فاتوره", "ضريبيه", "اهلا", "شكرا", "الاجمالي", "عرض", "نتمني", "البائع"]
PLACES = ["mall", "floor", "street", "retail", "s.a.e", "s a e", "college", "hall", "phase", "branch",
          "tower", "building"]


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


def all_amounts(lines):
    return [Decimal(a) for line in lines for a in re.findall(r"\d+\.\d{2}", line)]


def has_word(low, words):
    return any(re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", low) for word in words)


def find_currency(text):
    for code, signs in CURRENCY_SIGNS.items():
        if any(re.search(sign, text) for sign in signs):
            return code
    return None


def find_long_date(text):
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


def find_date(text):
    text = re.sub(r"\b20:(\d\d)(?=[/.-]\d)", r"20\1", text)
    found = find_long_date(text)
    if found:
        return found
    for day, month, year in re.findall(SHORT_DATE, text):
        try:
            found = Date(2000 + int(year), int(month), int(day))
        except ValueError:
            continue
        if Date(2010, 1, 1) <= found <= Date.today():
            return found.isoformat()
    return None


def looks_like_shop(text):
    low = normal(text).lower()
    if ":" in text or any(word in low for word in SHOP_SKIP):
        return False
    if len(clean_name(text).replace(" ", "")) < 4:
        return False
    if any(word in low for word in HEADINGS + PLACES):
        return False
    return not (re.search(r"\d+[.,]\d{2}\b", text) or "www" in low or ".com" in low)


def find_shop(results, lines):
    top = [r for r in results if r[2][1] > 0.5 and looks_like_shop(r[0])]
    if not top:
        return None
    highest = max(top, key=lambda r: r[2][1] + r[2][3])
    tallest = max(top, key=lambda r: r[2][3])
    pick = tallest if tallest[2][3] >= 2 * highest[2][3] else highest
    for line in lines:
        if pick[0] in line:
            return clean_name(line)
    return clean_name(pick[0])


def total_amount(line):
    line = re.sub(r"\.{2,}", ".", line)
    line = re.sub(r"\d+(?:\.\d+)?-(?!\d)", " ", line)
    line = re.sub(r"(?<=\d)،(?=\d)", ".", line)
    line = re.sub(r"(?<=\d) ?\. ?(?=\d)", ".", line)
    decimals = re.findall(r"\d+\.\d{1,3}\b", line)
    if decimals:
        return Decimal(decimals[-1])
    whole = re.findall(r"\b\d{1,4}\b", line)
    return Decimal(whole[-1]) if whole else None


def candidates(lines, words, skip):
    found = []
    for number, line in enumerate(lines):
        low = line.lower()
        if re.search(SUBTOTAL, low) or any(word in low for word in skip):
            continue
        if not any(word in low for word in words):
            continue
        value = total_amount(line)
        if not value and number + 1 < len(lines) and re.fullmatch(JUST_A_NUMBER, lines[number + 1].lower()):
            value = total_amount(lines[number + 1])
        if value:
            found.append((number, value))
    return found


def plausible(lines, number, total, vat):
    if vat is not None and vat >= total:
        return False
    above = [a for a in all_amounts(lines[:number]) if total * Decimal("1.5") < a <= total * 10]
    return not above


def find_total(lines, vat):
    first_choice = candidates(lines, TOTAL_WORDS, NOT_TOTAL + ["قبل"] + TOTAL_SKIP)
    second_choice = candidates(lines, PAID_WORDS + ["قبل"], NOT_TOTAL)
    for group in (first_choice, second_choice):
        for number, total in reversed(group):
            clear = re.search(CLEAR_TOTAL, lines[number].lower()) and (vat is None or vat < total)
            if clear or plausible(lines, number, total, vat):
                return total
    return None


def find_vat(lines):
    for words in (VAT_FIRST, ["tax"]):
        for line in lines:
            low = line.lower()
            if not has_word(low, words) or has_word(low, VAT_SKIP):
                continue
            if "total" in low and "already" not in low:
                continue
            line = re.sub(r"\(?\d+(?:[.,]\d+)?\s*[%x]\)?", " ", line, flags=re.I)
            line = re.sub(r"(?<=\d) ?, ?(?=\d{2}\b)", ".", line)
            found = re.findall(r"\d+\.\d{2,3}\b", line)
            if found:
                return Decimal(found[-1])
    return None


def read_results(results):
    lines = group_lines(results)
    if not lines:
        return dict.fromkeys(FIELDS)
    normal_lines = [normal(line) for line in lines]
    text = " ".join(normal_lines).lower()
    vat = find_vat(normal_lines)
    total = find_total(normal_lines, None)
    if vat is not None and total and vat > total * Decimal("0.2"):
        vat = None
    return {"shop": find_shop(results, lines), "date": find_date(text),
            "total": find_total(normal_lines, vat), "vat": vat, "currency": find_currency(text)}


def read_receipt(image):
    image = ImageOps.exif_transpose(image)
    results = ocrmac.OCR(prepare(image), language_preference=["ar-SA", "en-US"]).recognize()
    return read_results(results)
