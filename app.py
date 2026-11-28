"""Faculty Suitability Recommender - Flask backend.

Recommendation only. Final decision rests with the HR panel.

The parameters (features) and their weights are configured at run time by an admin on the
Parameters page and stored in parameters.json. Protected attributes (gender, age, religion,
caste, marital status and similar) are refused as parameter names.
"""
import copy
import functools
import hashlib
import io
import json
import math
import os
import random
import re
import secrets
import tempfile
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file, session
from werkzeug.security import check_password_hash, generate_password_hash

from forest import WeightedForest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "faculty_model.pkl")
CONFIG_PATH = os.path.join(BASE_DIR, "parameters.json")
SECRET_PATH = os.path.join(BASE_DIR, ".secret_key")

TARGET = "Suitable"
MIN_TRAIN_ROWS = 10
MAX_TRAIN_ROWS = 100
MAX_TEST_ROWS = 1000
MAX_UPLOAD_MB = 5
MAX_PARAMETERS = 30
MIN_PASSWORD_LEN = 6

DEFAULT_PARAMETERS = [
    {"key": "Highest_Qualification", "label": "Highest Qualification", "type": "choice",
     "choices": ["Master's", "PhD pursuing", "PhD awarded"], "weight": 15},
    {"key": "NET_SET_Qualified", "label": "NET/SET Qualified", "type": "choice",
     "choices": ["No", "Yes"], "weight": 10},
    {"key": "Teaching_Experience_Yrs", "label": "Teaching Experience (Years)", "type": "number",
     "min": 0, "max": 40, "decimals": 1, "weight": 15},
    {"key": "Research_Publications", "label": "Research Publications", "type": "number",
     "min": 0, "max": 100, "decimals": 0, "weight": 15},
    {"key": "Demo_Lecture_Score", "label": "Demo Lecture Score", "type": "number",
     "min": 0, "max": 10, "decimals": 1, "weight": 25},
    {"key": "Interview_Score", "label": "Interview Score", "type": "number",
     "min": 0, "max": 10, "decimals": 1, "weight": 20},
]

# Words that would make a parameter a protected personal characteristic.
PROTECTED_WORDS = {
    "gender", "sex", "age", "aged", "religion", "religious", "caste", "castes", "subcaste",
    "marital", "married", "marriage", "unmarried", "spouse", "birth", "dob", "race", "ethnic",
    "ethnicity",
}


def _secret_key():
    try:
        with open(SECRET_PATH, encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    except OSError:
        pass
    key = secrets.token_hex(32)
    try:
        with open(SECRET_PATH, "w", encoding="utf-8") as f:
            f.write(key)
    except OSError:
        pass
    return key


app = Flask(__name__)
app.secret_key = _secret_key()
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


class ValidationError(Exception):
    pass


def _norm(text):
    """'NET/SET Qualified' -> 'netsetqualified' (lower-case, letters and digits only)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


# ---------------------------------------------------------------------------
# Parameter configuration (parameters.json)
# ---------------------------------------------------------------------------
def load_config():
    cfg = {}
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as e:
        print(f"WARNING: could not read {CONFIG_PATH} ({e}); using default parameters.")
    if not isinstance(cfg, dict):
        cfg = {}
    if not isinstance(cfg.get("parameters"), list) or not cfg["parameters"]:
        cfg["parameters"] = copy.deepcopy(DEFAULT_PARAMETERS)
    cfg.setdefault("admin_password_hash", None)
    return cfg


def save_config(cfg):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(CONFIG_PATH), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    os.replace(tmp, CONFIG_PATH)


def get_parameters():
    return load_config()["parameters"]


def active_parameters(params=None):
    """Parameters with weight > 0 are used for data entry and training."""
    return [p for p in (params if params is not None else get_parameters()) if p.get("weight", 0) > 0]


def signature(active):
    """Fingerprint of everything that affects training; a change means the model is out of date."""
    sig = [[p["key"], p["type"], p.get("min"), p.get("max"), p.get("decimals"), p.get("choices"),
            p["weight"]] for p in active]
    return hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]


def weight_shares(active):
    total = sum(p["weight"] for p in active) or 1
    return {p["key"]: round(p["weight"] / total * 100, 1) for p in active}


def _protected_hit(label):
    for token in re.findall(r"[a-z]+", label.lower()):
        if token in PROTECTED_WORDS:
            return token
    return None


def _param_number(value, where, what):
    if isinstance(value, bool) or value is None or (isinstance(value, str) and not value.strip()):
        raise ValidationError(f"{where}: {what} is required.")
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{where}: {what} must be a number.")
    if num != num or abs(num) > 1e9:
        raise ValidationError(f"{where}: {what} must be a sensible number.")
    return num


def _make_key(label, used):
    base = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")[:40] or "Parameter"
    if base[0].isdigit():
        base = "P_" + base
    key, n = base, 2
    while key.lower() in used or key in ("Name", "Suitable", "Actual"):
        key, n = f"{base}_{n}", n + 1
    return key


def validate_parameters(items, existing):
    """Check an admin-submitted parameter list and return the cleaned version to save."""
    if not isinstance(items, list) or not items:
        raise ValidationError("Add at least one parameter.")
    if len(items) > MAX_PARAMETERS:
        raise ValidationError(f"At most {MAX_PARAMETERS} parameters are allowed.")
    existing_keys = {p["key"] for p in existing}
    out, used_keys, used_labels = [], set(), set()
    for i, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValidationError(f"Parameter {i}: invalid data.")
        label = re.sub(r"\s+", " ", str(item.get("label") or "")).strip()
        if not label:
            raise ValidationError(f"Parameter {i}: the name is empty.")
        if len(label) > 60:
            raise ValidationError(f"Parameter {i}: the name is longer than 60 characters.")
        where = f"Parameter {i} ('{label}')"
        hit = _protected_hit(label)
        if hit:
            raise ValidationError(
                f"{where}: '{hit}' refers to a protected personal characteristic and cannot be used. "
                "Selection must not depend on gender, age, religion, caste, marital status or similar.")
        n = _norm(label)
        if not n:
            raise ValidationError(f"{where}: the name must contain letters or numbers.")
        if n in RESERVED_HEADERS:
            raise ValidationError(f"{where}: this name is reserved for the template's own columns. Choose another.")
        if n in used_labels:
            raise ValidationError(f"{where}: another parameter already has this name.")
        used_labels.add(n)

        ptype = item.get("type")
        if ptype not in ("number", "choice"):
            raise ValidationError(f"{where}: type must be 'number' or 'choice'.")
        weight = _param_number(item.get("weight"), where, "weight")
        if weight < 0 or weight > 100:
            raise ValidationError(f"{where}: weight must be between 0 and 100.")
        p = {"label": label, "type": ptype}

        if ptype == "number":
            lo = _param_number(item.get("min"), where, "minimum")
            hi = _param_number(item.get("max"), where, "maximum")
            if lo >= hi:
                raise ValidationError(f"{where}: minimum must be less than maximum.")
            dec = _param_number(item.get("decimals", 1), where, "decimal places")
            if dec not in (0, 1, 2, 3):
                raise ValidationError(f"{where}: decimal places must be 0, 1, 2 or 3.")
            p.update({"min": int(lo) if lo == int(lo) else lo, "max": int(hi) if hi == int(hi) else hi,
                      "decimals": int(dec)})
        else:
            raw = item.get("choices")
            if isinstance(raw, str):
                raw = raw.split(",")
            if not isinstance(raw, list):
                raise ValidationError(f"{where}: enter the choices separated by commas.")
            choices = [re.sub(r"\s+", " ", str(c)).strip() for c in raw if str(c).strip()]
            if len(choices) < 2 or len(choices) > 10:
                raise ValidationError(f"{where}: give between 2 and 10 choices, separated by commas.")
            seen = set()
            for c in choices:
                if len(c) > 40:
                    raise ValidationError(f"{where}: choice '{c[:20]}...' is longer than 40 characters.")
                if '"' in c or "," in c:
                    raise ValidationError(f"{where}: a choice cannot contain commas or double quotes.")
                if not _norm(c):
                    raise ValidationError(f"{where}: choice '{c}' must contain letters or numbers.")
                if _norm(c) in seen:
                    raise ValidationError(f"{where}: choice '{c}' is listed twice.")
                seen.add(_norm(c))
            if len(",".join(choices)) > 250:
                raise ValidationError(f"{where}: the choices are too long in total (Excel allows 250 characters).")
            p["choices"] = choices

        key = item.get("key")
        if not (isinstance(key, str) and key in existing_keys and key.lower() not in used_keys):
            key = _make_key(label, used_keys | {k.lower() for k in existing_keys})
        used_keys.add(key.lower())
        p = {"key": key, **p, "weight": int(weight) if weight == int(weight) else round(weight, 2)}
        out.append(p)

    if not active_parameters(out):
        raise ValidationError("At least one parameter must have a weight above 0.")
    return out


# ---------------------------------------------------------------------------
# Row validation
# ---------------------------------------------------------------------------
def _to_number(value, field, row_no):
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValidationError(f"Row {row_no}: '{field}' is empty.")
    if isinstance(value, bool):
        raise ValidationError(f"Row {row_no}: '{field}' must be a number.")
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"Row {row_no}: '{field}' must be a number (got '{value}').")
    if num != num or num in (float("inf"), float("-inf")):
        raise ValidationError(f"Row {row_no}: '{field}' must be a finite number.")
    return num


def validate_features(row, row_no, params):
    if not isinstance(row, dict):
        raise ValidationError(f"Row {row_no}: must be an object.")
    clean = {}
    for p in params:
        num = _to_number(row.get(p["key"]), p["label"], row_no)
        if p["type"] == "choice":
            n = len(p["choices"])
            if num != int(num) or not 0 <= num < n:
                opts = ", ".join(f"{i} = {c}" for i, c in enumerate(p["choices"]))
                raise ValidationError(f"Row {row_no}: '{p['label']}' must be one of: {opts} (got {num:g}).")
            num = int(num)
        else:
            lo, hi = p["min"], p["max"]
            if num < lo or num > hi:
                raise ValidationError(f"Row {row_no}: '{p['label']}' must be between {lo:g} and {hi:g} (got {num:g}).")
            if p.get("decimals", 1) == 0 and num != int(num):
                raise ValidationError(f"Row {row_no}: '{p['label']}' must be a whole number (got {num:g}).")
        clean[p["key"]] = num
    return clean


def get_rows(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValidationError("Request body must be JSON like {\"rows\": [...]}.")
    return payload["rows"]


# ---------------------------------------------------------------------------
# Excel / CSV templates and upload parsing
# ---------------------------------------------------------------------------
FIXED_HEADERS = {"Name": "Applicant Name", "Suitable": "Outcome", "Actual": "Actual Outcome (optional)"}
HEADER_ALIASES = {
    "Name": ["applicantname", "name", "applicant", "candidatename", "candidate"],
    "Suitable": ["outcome", "suitable", "result", "decision", "hrdecision"],
    "Actual": ["actualoutcomeoptional", "actualoutcome", "actual", "outcome", "suitable", "decision"],
}
RESERVED_HEADERS = {a for aliases in HEADER_ALIASES.values() for a in aliases}
OUTCOME_LABELS = ["Not Suitable", "Suitable"]
OUTCOME_MAP = {"suitable": 1, "yes": 1, "y": 1, "selected": 1,
               "notsuitable": 0, "unsuitable": 0, "no": 0, "n": 0, "rejected": 0, "notselected": 0}
YES_NO_SYNONYMS = {"y": "yes", "true": "yes", "n": "no", "false": "no"}


def template_columns(kind, params):
    return ["Name"] + [p["key"] for p in params] + (["Suitable"] if kind == "train" else ["Actual"])


def header_of(key, pmap):
    return pmap[key]["label"] if key in pmap else FIXED_HEADERS[key]


def _is_blank(value):
    return value is None or (isinstance(value, float) and value != value) or \
        (isinstance(value, str) and value.strip() == "")


def _cell_value(value, key, row_no, pmap):
    """Convert one spreadsheet cell into the value the API expects (choice labels -> codes)."""
    if _is_blank(value):
        return ""
    if key == "Name":
        return str(value).strip()
    if isinstance(value, bool):
        return int(value)
    if not isinstance(value, str):
        return float(value)
    value = value.strip()
    n = _norm(value)
    p = pmap.get(key)
    if key in ("Suitable", "Actual"):
        if n in OUTCOME_MAP:
            return OUTCOME_MAP[n]
        if key == "Actual" and n in ("unknown", "na", "pending"):
            return ""
        hint = "Use Suitable or Not Suitable"
    elif p["type"] == "choice":
        normed = [_norm(c) for c in p["choices"]]
        if n in normed:
            return normed.index(n)
        if YES_NO_SYNONYMS.get(n) in normed:
            return normed.index(YES_NO_SYNONYMS[n])
        hint = "Use one of: " + ", ".join(p["choices"])
    else:
        hint = "It must be a number"
    try:
        return float(value)
    except ValueError:
        raise ValidationError(f"Excel row {row_no}: '{header_of(key, pmap)}' value '{value}' is not recognised. {hint}.")


def _read_table(file_storage):
    filename = (file_storage.filename or "").lower()
    data = file_storage.read()
    if not data:
        raise ValidationError("The uploaded file is empty.")
    if filename.endswith(".xls"):
        raise ValidationError("Old .xls files are not supported. In Excel use File > Save As > Excel Workbook (.xlsx) or CSV.")
    if filename.endswith((".xlsx", ".xlsm")):
        try:
            return pd.read_excel(io.BytesIO(data), sheet_name=0, dtype=object, engine="openpyxl")
        except Exception as e:
            raise ValidationError(f"Could not read the Excel file: {e}")
    if filename.endswith(".csv"):
        for enc in ("utf-8-sig", "cp1252"):
            try:
                return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding=enc)
            except UnicodeDecodeError:
                continue
            except Exception as e:
                raise ValidationError(f"Could not read the CSV file: {e}")
        raise ValidationError("Could not read the CSV file's text encoding. Save it as 'CSV UTF-8'.")
    raise ValidationError("Please upload an Excel (.xlsx) or CSV (.csv) file.")


def parse_upload(file_storage, kind, params):
    df = _read_table(file_storage)
    pmap = {p["key"]: p for p in params}

    # Match columns by header text (ignoring case, spaces and punctuation).
    by_norm = {}
    for c in df.columns:
        by_norm.setdefault(_norm(c), c)
    colmap = {}
    for key in template_columns(kind, params):
        aliases = HEADER_ALIASES.get(key) or [_norm(pmap[key]["label"]), _norm(key)]
        for alias in aliases:
            if alias in by_norm and by_norm[alias] not in colmap.values():
                colmap[key] = by_norm[alias]
                break
    required = [p["key"] for p in params] + (["Suitable"] if kind == "train" else [])
    missing = [header_of(k, pmap) for k in required if k not in colmap]
    if missing:
        raise ValidationError("Missing column(s): " + ", ".join(missing) +
                              ". Please use the template downloaded from this page "
                              "(download a new one if the parameters were changed).")

    rows = []
    for pos, (_, rec) in enumerate(df.iterrows()):
        excel_row = pos + 2  # row 1 is the header
        raw = {k: rec[colmap[k]] for k in colmap}
        if all(_is_blank(v) for v in raw.values()):
            continue  # skip completely empty lines
        row = {k: _cell_value(v, k, excel_row, pmap) for k, v in raw.items()}
        try:
            validate_features(row, excel_row, params)
        except ValidationError as e:
            raise ValidationError("Excel r" + str(e)[1:])
        if kind == "train" and row.get("Suitable") not in (0, 1):
            raise ValidationError(f"Excel row {excel_row}: 'Outcome' must be Suitable or Not Suitable.")
        if kind == "test" and row.get("Actual", "") not in ("", 0, 1):
            raise ValidationError(f"Excel row {excel_row}: 'Actual Outcome' must be blank, Suitable or Not Suitable.")
        rows.append(row)

    if not rows:
        raise ValidationError("No data rows found in the file.")
    limit = MAX_TRAIN_ROWS if kind == "train" else MAX_TEST_ROWS
    if len(rows) > limit:
        raise ValidationError(f"The file has {len(rows)} data rows; at most {limit} are allowed here.")
    return rows


def _allowed_text(p):
    if p["type"] == "choice":
        codes = " / ".join(str(i) for i in range(len(p["choices"])))
        return " / ".join(p["choices"]) + f"   (codes {codes} also accepted)"
    whole = p.get("decimals", 1) == 0
    return f"{'Whole number' if whole else 'Number'} {p['min']:g} to {p['max']:g}"


def build_xlsx_template(kind, params):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    cols = template_columns(kind, params)
    pmap = {p["key"]: p for p in params}
    wb = Workbook()
    ws = wb.active
    ws.title = "Training Data" if kind == "train" else "Applicants"
    for i, key in enumerate(cols, start=1):
        c = ws.cell(row=1, column=i, value=header_of(key, pmap))
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E8C")
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = 26 if key in ("Name", "Actual") else 20
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"
    last_row = (MAX_TRAIN_ROWS if kind == "train" else MAX_TEST_ROWS) + 1

    def rng(key):
        col = ws.cell(row=1, column=cols.index(key) + 1).column_letter
        return f"{col}2:{col}{last_row}"

    def add_list(key, labels):
        dv = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Invalid value",
                            error="Choose from the list: " + ", ".join(labels))
        ws.add_data_validation(dv)
        dv.add(rng(key))

    for p in params:
        if p["type"] == "choice":
            # Commas inside a choice would split Excel's list, so those columns get no dropdown.
            if not any("," in c for c in p["choices"]):
                add_list(p["key"], p["choices"])
        else:
            whole = p.get("decimals", 1) == 0
            dv = DataValidation(type="whole" if whole else "decimal", operator="between",
                                formula1=f"{p['min']:g}", formula2=f"{p['max']:g}", allow_blank=True,
                                showErrorMessage=True, errorTitle="Out of range",
                                error=f"Enter a {'whole ' if whole else ''}number between {p['min']:g} and {p['max']:g}.")
            ws.add_data_validation(dv)
            dv.add(rng(p["key"]))
    add_list("Suitable" if kind == "train" else "Actual", OUTCOME_LABELS)

    # Instructions on a second sheet (uploads always read the first sheet).
    info = wb.create_sheet("Instructions")
    for col, w in (("A", 32), ("B", 70), ("C", 14), ("D", 12)):
        info.column_dimensions[col].width = w
    title = "Training" if kind == "train" else "Testing"
    shares = weight_shares(params)
    lines = [
        (f"Faculty Suitability Recommender - {title} template",),
        ("Fill one applicant per row on the first sheet. Keep the header row as it is.",),
        ("Recommendation only - final decision by HR panel.",),
        (),
        ("Column", "Allowed values", "Required", "Weight"),
        ("Applicant Name", "Any text", "Optional" if kind == "train" else "Recommended", ""),
    ]
    lines += [(p["label"], _allowed_text(p), "Yes", f"{shares[p['key']]}%") for p in params]
    if kind == "train":
        lines += [("Outcome", "Suitable / Not Suitable - the HR panel's past decision", "Yes", ""), (),
                  (f"Enter {MIN_TRAIN_ROWS} to {MAX_TRAIN_ROWS} rows, including both Suitable and Not Suitable outcomes.",)]
    else:
        lines += [("Actual Outcome (optional)", "Suitable / Not Suitable, or leave blank. Fill only to measure test accuracy.", "No", ""), (),
                  (f"Up to {MAX_TEST_ROWS} applicants per file.",)]
    lines += [("If the parameters are changed in the app, download a new template.",),
              ("Never add these columns:", "Gender, age, religion, caste, marital status (not used by the model)")]
    for r, vals in enumerate(lines, start=1):
        for c, v in enumerate(vals, start=1):
            info.cell(row=r, column=c, value=v)
    info["A1"].font = Font(bold=True, size=13)
    for c in ("A5", "B5", "C5", "D5"):
        info[c].font = Font(bold=True)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def _csv_cell(text):
    return '"' + text.replace('"', '""') + '"' if re.search(r'[",\r\n]', text) else text


def build_csv_template(kind, params):
    pmap = {p["key"]: p for p in params}
    header = ",".join(_csv_cell(header_of(k, pmap)) for k in template_columns(kind, params))
    return io.BytesIO(("﻿" + header + "\r\n").encode("utf-8"))  # BOM so Excel opens it as UTF-8


# ---------------------------------------------------------------------------
# Weighted score, campus profile and sample data
# ---------------------------------------------------------------------------
DEFAULT_CAMPUS = {
    "total_faculty": 120, "masters": 50, "phd_pursuing": 30, "phd_completed": 40,
    "avg_publications": 8, "avg_experience": 9,
    "qual_key": "Highest_Qualification", "pubs_key": "Research_Publications",
    "exp_key": "Teaching_Experience_Yrs",
}


def _scaled(p, value):
    """A parameter value on a 0-1 scale (choices: first = 0, last = 1)."""
    if p["type"] == "choice":
        return float(value) / (len(p["choices"]) - 1)
    return min(1.0, max(0.0, (float(value) - p["min"]) / (p["max"] - p["min"])))


def weighted_score(row, params):
    """0-100: each parameter scaled 0-1, times its share of the total weight."""
    shares = weight_shares(params)
    return _round1(sum(shares[p["key"]] * _scaled(p, row[p["key"]]) for p in params))


def _round1(x):
    """Round half up to 1 decimal - identical to the browser's Math.round(x * 10) / 10."""
    return math.floor(x * 10 + 0.5) / 10


def _valid_link(params, key, kind):
    p = next((x for x in params if x["key"] == key), None)
    if not p:
        return None
    if kind == "qual":
        return p if p["type"] == "choice" and len(p["choices"]) == 3 else None
    return p if p["type"] == "number" else None


def get_campus(cfg=None):
    cfg = cfg or load_config()
    c = cfg.get("campus")
    is_default = not isinstance(c, dict)
    c = dict(DEFAULT_CAMPUS) if is_default else {**DEFAULT_CAMPUS, **c}
    c["is_default"] = is_default
    return c


def campus_benchmark(params, campus):
    """Weighted score of an 'average current faculty member' - the pass mark for sample data.

    Qualification, publications and experience come from the campus profile; any other
    parameter is taken at the middle of its range.
    """
    shares = weight_shares(params)
    qual = _valid_link(params, campus.get("qual_key"), "qual")
    pubs = _valid_link(params, campus.get("pubs_key"), "num")
    exp = _valid_link(params, campus.get("exp_key"), "num")
    counted = campus["masters"] + campus["phd_pursuing"] + campus["phd_completed"]
    total = 0.0
    for p in params:
        if qual and p["key"] == qual["key"] and counted:
            b = (campus["phd_pursuing"] * 1 + campus["phd_completed"] * 2) / counted / 2
        elif pubs and p["key"] == pubs["key"]:
            b = _scaled(p, campus["avg_publications"])
        elif exp and p["key"] == exp["key"]:
            b = _scaled(p, campus["avg_experience"])
        else:
            b = 0.5
        total += shares[p["key"]] * b
    return _round1(total)


def validate_campus(payload, params):
    if not isinstance(payload, dict):
        raise ValidationError("Invalid campus profile.")

    def whole(field, label, lo=0, hi=1_000_000):
        v = _param_number(payload.get(field), "Campus profile", label)
        if v != int(v) or not lo <= v <= hi:
            raise ValidationError(f"Campus profile: {label} must be a whole number from {lo} to {hi:,}.")
        return int(v)

    def amount(field, label, hi):
        v = _param_number(payload.get(field), "Campus profile", label)
        if not 0 <= v <= hi:
            raise ValidationError(f"Campus profile: {label} must be between 0 and {hi}.")
        return round(v, 2)

    c = {
        "total_faculty": whole("total_faculty", "total faculty", 1),
        "masters": whole("masters", "Master's count"),
        "phd_pursuing": whole("phd_pursuing", "PhD pursuing count"),
        "phd_completed": whole("phd_completed", "PhD completed count"),
        "avg_publications": amount("avg_publications", "average publications", 10000),
        "avg_experience": amount("avg_experience", "average experience", 60),
    }
    counted = c["masters"] + c["phd_pursuing"] + c["phd_completed"]
    if counted == 0:
        raise ValidationError("Campus profile: enter at least one faculty member in Master's / PhD pursuing / PhD completed.")
    if counted > c["total_faculty"]:
        raise ValidationError(f"Campus profile: Master's + PhD pursuing + PhD completed ({counted}) is more than "
                              f"the total faculty ({c['total_faculty']}).")
    for field, kind, name, what in (
            ("qual_key", "qual", "Qualification", "a Choice parameter with exactly 3 choices (Master's, PhD pursuing, PhD awarded)"),
            ("pubs_key", "num", "Publications", "a Number parameter"),
            ("exp_key", "num", "Experience", "a Number parameter")):
        key = payload.get(field) or None
        if key and not _valid_link(params, key, kind):
            raise ValidationError(f"Campus profile: the {name} parameter must be {what}.")
        c[field] = key
    return c


def generate_samples(params, n, kind, campus, seed=None):
    """Demo applicants drawn from the campus profile, labelled by the weighted-score rule.

    - Qualification follows the campus Master's / PhD pursuing / PhD completed mix.
    - Publications and experience vary around the campus averages.
    - Other parameters vary across their range.
    Outcome rule (exact, no hidden noise): Suitable when the weighted score of the values shown
    is at least the campus benchmark (the score of an average current faculty member).
    """
    rnd = random.Random(seed)
    qual = _valid_link(params, campus.get("qual_key"), "qual")
    pubs = _valid_link(params, campus.get("pubs_key"), "num")
    exp = _valid_link(params, campus.get("exp_key"), "num")
    mix = [campus["masters"], campus["phd_pursuing"], campus["phd_completed"]]
    bench = campus_benchmark(params, campus)

    def number(p, value):
        value = min(p["max"], max(p["min"], round(value, p.get("decimals", 1))))
        return int(value) if p.get("decimals", 1) == 0 else value

    pool = []
    for _ in range(max(600, n * 8)):
        q = rnd.random()                       # applicant's overall strength
        tilt = 0.6 + 0.8 * q                   # averages 1.0, so campus averages are kept
        row = {}
        for p in params:
            if qual and p["key"] == qual["key"]:
                row[p["key"]] = rnd.choices([0, 1, 2], weights=mix)[0]
            elif pubs and p["key"] == pubs["key"]:
                avg = campus["avg_publications"]
                row[p["key"]] = number(p, rnd.gammavariate(1.5, avg / 1.5) * tilt if avg > 0 else 0)
            elif exp and p["key"] == exp["key"]:
                avg = campus["avg_experience"]
                row[p["key"]] = number(p, rnd.gammavariate(2.5, avg / 2.5) * tilt if avg > 0 else 0)
            else:
                frac = min(1.0, max(0.0, 0.65 * q + 0.35 * rnd.random()))
                if p["type"] == "choice":
                    row[p["key"]] = int(round(frac * (len(p["choices"]) - 1)))
                else:
                    row[p["key"]] = number(p, p["min"] + frac * (p["max"] - p["min"]))
        row[TARGET] = int(weighted_score(row, params) >= bench)
        pool.append(row)

    good = [r for r in pool if r[TARGET] == 1]
    bad = [r for r in pool if r[TARGET] == 0]
    meta = {"benchmark": bench, "natural_pass_pct": round(len(good) / len(pool) * 100, 1),
            "campus_is_default": campus.get("is_default", False)}
    if not good or not bad:
        side = "above" if not good else "below"
        raise ValidationError(f"With this campus profile and these weights no sample applicant scores {side} the "
                              f"campus benchmark ({bench}). Check the campus profile on the Parameters page.")
    if kind == "train":
        # Near 50/50 mix so the model sees enough of both outcomes.
        n_good = min(len(good), max(1, (n + 1) // 2))
        n_bad = min(len(bad), n - n_good)
        n_good = n - n_bad
        picked = rnd.sample(good, n_good) + rnd.sample(bad, n_bad)
        rnd.shuffle(picked)
        return picked, meta
    out = []
    for i, r in enumerate(rnd.sample(pool, n), start=1):
        r = dict(r)
        outcome = r.pop(TARGET)
        r["Name"] = f"Sample Applicant {i}"
        r["Actual"] = outcome if rnd.random() < 0.8 else ""   # some outcomes left unknown
        out.append(r)
    return out, meta


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def model_exists():
    return os.path.exists(MODEL_PATH)


def _load_bundle():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


def model_state():
    """Returns (bundle_or_None, status) where status is 'none', 'unreadable', 'stale' or 'ok'."""
    if not model_exists():
        return None, "none"
    bundle = _load_bundle()
    if not isinstance(bundle, dict) or not isinstance(bundle.get("model"), WeightedForest):
        return bundle if isinstance(bundle, dict) else None, "unreadable" if bundle is None else "stale"
    if bundle.get("signature") != signature(active_parameters()):
        return bundle, "stale"
    return bundle, "ok"


STALE_MSG = ("The parameters or weights were changed after the model was trained, "
             "so the model is out of date. Please retrain it on the Train page.")


def error(msg, code=400):
    return jsonify({"ok": False, "error": msg}), code


def admin_required(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("admin"):
            return error("Admin login required.", 401)
        return fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    bundle, status = model_state()
    info = None
    if bundle and status in ("ok", "stale"):
        info = {"rows": bundle.get("n_rows"), "accuracy": bundle.get("train_accuracy", 0),
                "trained_at": bundle.get("trained_at")}
    active = active_parameters()
    return render_template("index.html", status=status, info=info,
                           n_params=len(active), param_labels=[p["label"] for p in active])


@app.route("/train")
def train_page():
    return render_template("train.html")


@app.route("/test")
def test_page():
    return render_template("test.html")


@app.route("/parameters")
def parameters_page():
    return render_template("parameters.html")


@app.route("/template/<kind>.<fmt>")
def download_template(kind, fmt):
    if kind not in ("train", "test") or fmt not in ("xlsx", "csv"):
        return error("Unknown template.", 404)
    params = active_parameters()
    name = f"faculty_{'training' if kind == 'train' else 'testing'}_template.{fmt}"
    if fmt == "xlsx":
        return send_file(build_xlsx_template(kind, params), as_attachment=True, download_name=name,
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    return send_file(build_csv_template(kind, params), as_attachment=True, download_name=name, mimetype="text/csv")


# ---------------------------------------------------------------------------
# Parameters API
# ---------------------------------------------------------------------------
@app.route("/api/params", methods=["GET"])
def api_params():
    cfg = load_config()
    params = cfg["parameters"]
    active = active_parameters(params)
    campus = get_campus(cfg)
    return jsonify({"ok": True, "parameters": params, "active": active,
                    "campus": campus, "benchmark": campus_benchmark(active, campus),
                    "weight_shares": weight_shares(active), "signature": signature(active),
                    "limits": {"min_train": MIN_TRAIN_ROWS, "max_train": MAX_TRAIN_ROWS,
                               "max_test": MAX_TEST_ROWS}})


@app.route("/api/sample/<kind>", methods=["GET"])
def api_sample(kind):
    """Generated demo rows that fit the current parameters (?n=50)."""
    if kind not in ("train", "test"):
        return error("Unknown sample type.", 404)
    limit = MAX_TRAIN_ROWS if kind == "train" else MAX_TEST_ROWS
    low = MIN_TRAIN_ROWS if kind == "train" else 1
    try:
        n = int(request.args.get("n", 50 if kind == "train" else 10))
    except ValueError:
        return error("n must be a whole number.")
    if not low <= n <= limit:
        return error(f"Number of sample rows must be between {low} and {limit}.")
    seed = request.args.get("seed")
    try:
        rows, meta = generate_samples(active_parameters(), n, kind, get_campus(),
                                      seed=int(seed) if seed and seed.isdigit() else None)
    except ValidationError as e:
        return error(str(e))
    return jsonify({"ok": True, "rows": rows, "count": len(rows), **meta})


@app.route("/api/admin/campus", methods=["POST"])
@admin_required
def api_admin_campus():
    cfg = load_config()
    try:
        campus = validate_campus(request.get_json(silent=True), active_parameters(cfg["parameters"]))
    except ValidationError as e:
        return error(str(e))
    cfg["campus"] = campus
    save_config(cfg)
    c = get_campus(cfg)
    return jsonify({"ok": True, "campus": c, "benchmark": campus_benchmark(active_parameters(cfg["parameters"]), c)})


@app.route("/api/admin/status", methods=["GET"])
def api_admin_status():
    return jsonify({"ok": True, "password_set": bool(load_config().get("admin_password_hash")),
                    "logged_in": bool(session.get("admin"))})


def _password_from(payload, field="password"):
    pw = (payload or {}).get(field) if isinstance(payload, dict) else None
    if not isinstance(pw, str) or len(pw) < MIN_PASSWORD_LEN:
        raise ValidationError(f"Password must be at least {MIN_PASSWORD_LEN} characters.")
    if len(pw) > 128:
        raise ValidationError("Password is too long.")
    return pw


@app.route("/api/admin/setup", methods=["POST"])
def api_admin_setup():
    cfg = load_config()
    if cfg.get("admin_password_hash"):
        return error("An admin password is already set. Log in instead.", 409)
    try:
        pw = _password_from(request.get_json(silent=True))
    except ValidationError as e:
        return error(str(e))
    cfg["admin_password_hash"] = generate_password_hash(pw)
    save_config(cfg)
    session["admin"] = True
    return jsonify({"ok": True})


@app.route("/api/admin/login", methods=["POST"])
def api_admin_login():
    cfg = load_config()
    if not cfg.get("admin_password_hash"):
        return error("No admin password set yet.", 409)
    payload = request.get_json(silent=True) or {}
    pw = payload.get("password") if isinstance(payload, dict) else None
    if not isinstance(pw, str) or not check_password_hash(cfg["admin_password_hash"], pw):
        return error("Wrong password.", 401)
    session["admin"] = True
    return jsonify({"ok": True})


@app.route("/api/admin/logout", methods=["POST"])
def api_admin_logout():
    session.pop("admin", None)
    return jsonify({"ok": True})


@app.route("/api/admin/password", methods=["POST"])
@admin_required
def api_admin_password():
    cfg = load_config()
    payload = request.get_json(silent=True) or {}
    current = payload.get("current") if isinstance(payload, dict) else None
    if not isinstance(current, str) or not check_password_hash(cfg["admin_password_hash"], current):
        return error("Current password is wrong.", 401)
    try:
        pw = _password_from(payload, "new")
    except ValidationError as e:
        return error(str(e))
    cfg["admin_password_hash"] = generate_password_hash(pw)
    save_config(cfg)
    return jsonify({"ok": True})


@app.route("/api/admin/params", methods=["POST"])
@admin_required
def api_admin_save_params():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return error("Request body must be JSON like {\"parameters\": [...]}.")
    cfg = load_config()
    try:
        if payload.get("reset"):
            params = copy.deepcopy(DEFAULT_PARAMETERS)
        else:
            params = validate_parameters(payload.get("parameters"), cfg["parameters"])
    except ValidationError as e:
        return error(str(e))
    cfg["parameters"] = params
    save_config(cfg)
    _, status = model_state()
    return jsonify({"ok": True, "parameters": params, "model_status": status})


# ---------------------------------------------------------------------------
# Data API
# ---------------------------------------------------------------------------
@app.route("/api/upload/<kind>", methods=["POST"])
def api_upload(kind):
    """Parse an uploaded Excel/CSV file and return its rows so the page can show them for review."""
    if kind not in ("train", "test"):
        return error("Unknown upload type.", 404)
    f = request.files.get("file")
    if f is None or not f.filename:
        return error("Choose an Excel (.xlsx) or CSV file to upload.")
    try:
        rows = parse_upload(f, kind, active_parameters())
    except ValidationError as e:
        return error(str(e))
    return jsonify({"ok": True, "rows": rows, "count": len(rows)})


@app.errorhandler(413)
def too_large(_e):
    return error(f"File is too large (max {MAX_UPLOAD_MB} MB).", 413)


@app.route("/api/train", methods=["POST"])
def api_train():
    params = active_parameters()
    try:
        rows = get_rows(request.get_json(silent=True))
        if len(rows) < MIN_TRAIN_ROWS:
            raise ValidationError(f"At least {MIN_TRAIN_ROWS} training rows are required (got {len(rows)}).")
        if len(rows) > MAX_TRAIN_ROWS:
            raise ValidationError(f"At most {MAX_TRAIN_ROWS} training rows are allowed (got {len(rows)}).")
        records = []
        for i, row in enumerate(rows, start=1):
            clean = validate_features(row, i, params)
            y = _to_number(row.get(TARGET), "Outcome", i)
            if y not in (0, 1):
                raise ValidationError(f"Row {i}: 'Outcome' must be 0 (Not Suitable) or 1 (Suitable).")
            clean[TARGET] = int(y)
            records.append(clean)
    except ValidationError as e:
        return error(str(e))

    df = pd.DataFrame(records)
    if df[TARGET].nunique() < 2:
        return error("Training data must contain both classes: at least one Suitable and one Not Suitable row.")

    keys = [p["key"] for p in params]
    X, y = df[keys].to_numpy(dtype=float), df[TARGET].to_numpy()
    model = WeightedForest().fit(X, y, [p["weight"] for p in params])
    acc = model.score(X, y)
    shares = weight_shares(params)
    importance = sorted(
        [{"key": p["key"], "label": p["label"], "weight_pct": shares[p["key"]],
          "importance_pct": round(float(model.importance_[i]) * 100, 1),
          "trees_pct": round(float(model.usage_[i]) * 100, 1)} for i, p in enumerate(params)],
        key=lambda d: -d["importance_pct"])

    joblib.dump({
        "model": model, "params": copy.deepcopy(params), "signature": signature(params),
        "n_rows": len(df), "train_accuracy": acc, "importance": importance, "training_rows": records,
        "trained_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }, MODEL_PATH)
    return jsonify({
        "ok": True,
        "rows": len(df),
        "suitable": int(y.sum()),
        "not_suitable": int(len(y) - y.sum()),
        "train_accuracy": round(acc * 100, 1),
        "feature_importance": importance,
    })


@app.route("/api/model", methods=["GET"])
def api_model_info():
    """Status of the saved model, plus the rows it was trained on (for editing and retraining)."""
    bundle, status = model_state()
    if status == "none":
        return jsonify({"ok": True, "exists": False, "status": status})
    if not bundle:
        return jsonify({"ok": True, "exists": True, "readable": False, "status": status})
    return jsonify({
        "ok": True, "exists": True, "readable": True, "status": status,
        "rows": bundle.get("n_rows"),
        "train_accuracy": round(float(bundle.get("train_accuracy", 0)) * 100, 1),
        "trained_at": bundle.get("trained_at"),
        "training_rows": bundle.get("training_rows") or [],
        "importance": bundle.get("importance") if status == "ok" else None,
    })


@app.route("/api/model/clear", methods=["POST"])
def api_model_clear():
    """Delete the saved model so it can be retrained from scratch."""
    if not model_exists():
        return jsonify({"ok": True, "cleared": False, "message": "There was no trained model to clear."})
    try:
        os.remove(MODEL_PATH)
    except OSError as e:
        return error(f"Could not delete faculty_model.pkl: {e}", 500)
    return jsonify({"ok": True, "cleared": True, "message": "Trained model cleared."})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    bundle, status = model_state()
    if status == "none":
        return error("No trained model found. Please train the model on the Train page first.")
    if status == "unreadable":
        return error("Saved model could not be loaded. Please retrain.", 500)
    if status == "stale":
        return error(STALE_MSG)
    params = bundle["params"]
    try:
        rows = get_rows(request.get_json(silent=True))
        if not rows:
            raise ValidationError("Add at least one applicant to predict.")
        if len(rows) > MAX_TEST_ROWS:
            raise ValidationError(f"At most {MAX_TEST_ROWS} applicants per prediction.")
        records, names, actuals = [], [], []
        for i, row in enumerate(rows, start=1):
            records.append(validate_features(row, i, params))
            names.append(str(row.get("Name") or f"Applicant {i}").strip()[:100])
            actual = row.get("Actual")
            if actual in (None, "", "unknown", "Unknown"):
                actuals.append(None)
            else:
                a = _to_number(actual, "Actual", i)
                if a not in (0, 1):
                    raise ValidationError(f"Row {i}: 'Actual' must be blank, 0 or 1.")
                actuals.append(int(a))
    except ValidationError as e:
        return error(str(e))

    X = pd.DataFrame(records)[[p["key"] for p in params]].to_numpy(dtype=float)
    proba = bundle["model"].predict_proba(X)[:, 1]

    results, correct, labelled = [], 0, 0
    for name, pr, actual in zip(names, proba, actuals):
        p = int(pr >= 0.5)
        item = {
            "name": name,
            "prediction": p,
            "label": "SUITABLE" if p == 1 else "NOT SUITABLE",
            "probability_suitable": round(float(pr) * 100, 1),
            "confidence": round(float(pr if p == 1 else 1 - pr) * 100, 1),
            "actual": actual,
        }
        if actual is not None:
            labelled += 1
            item["correct"] = actual == p
            correct += int(actual == p)
        results.append(item)

    return jsonify({
        "ok": True,
        "results": results,
        "test_accuracy": round(correct / labelled * 100, 1) if labelled else None,
        "labelled": labelled,
        "correct": correct,
        "note": "Recommendation only - final decision by HR panel.",
    })


if __name__ == "__main__":
    print("Faculty Suitability Recommender running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
