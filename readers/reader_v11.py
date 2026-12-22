"""Reads the shop, date, total and VAT with one trained line model and flags fields it is unsure of (v11)."""
from pathlib import Path

import joblib
import numpy as np
from ocrmac import ocrmac
from PIL import ImageOps
from scipy.sparse import csr_matrix, hstack

import line_prep
import reader_v9

FIELDS = ["shop", "date", "total", "vat"]
TEXT_PARTS = ["shape", "context", "heading"]
MODEL = joblib.load(Path(__file__).resolve().parent.parent / "models" / "line_model.joblib")


def inputs(lines, model=MODEL):
    letters = [model["letters"][part].transform([line[part] for line in lines]) for part in TEXT_PARTS]
    facts = model["facts_scaler"].transform(np.array([line["facts"] for line in lines], dtype=float))
    sparse = hstack(letters + [csr_matrix(facts)]).tocsr()
    squeezed = [model["svd"][part].transform(block) for part, block in zip(TEXT_PARTS, letters)]
    dense = model["dense_scaler"].transform(np.hstack(squeezed + [facts]))
    return sparse, dense


def line_scores(lines, model=MODEL):
    sparse, dense = inputs(lines, model)
    return {field: (model["logistic"][field].predict_proba(sparse)[:, 1]
                    + model["boosting"][field].predict_proba(dense)[:, 1]) / 2 for field in FIELDS}


def read_results(results, model=MODEL):
    lines = line_prep.describe(results)
    found = {}
    if not lines:
        for field in FIELDS:
            found[field], found[f"{field}_confidence"], found[f"{field}_unsure"] = None, 0.0, True
        return found
    scores = line_scores(lines, model)
    for field in FIELDS:
        best = int(np.argmax(scores[field]))
        confidence = float(scores[field][best])
        unsure = confidence < model["cut_off"][field]
        found[field] = None if unsure else line_prep.line_value(field, lines[best]["text"])
        found[f"{field}_confidence"] = round(confidence, 3)
        found[f"{field}_unsure"] = unsure
    return found


def read_receipt(image):
    image = ImageOps.exif_transpose(image)
    results = ocrmac.OCR(reader_v9.prepare(image), language_preference=["ar-SA", "en-US"]).recognize()
    return read_results(results)
