"""API checks with Flask's test client. Run: python test_api.py

Runs against a temporary local store (never the real files), then repeats the key flows against a
fake Upstash Redis REST server and in simulated Vercel mode.
"""
import io
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

for var in ("VERCEL", "SECRET_KEY", "ADMIN_PASSWORD", "KV_REST_API_URL", "KV_REST_API_TOKEN",
            "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"):
    os.environ.pop(var, None)          # behave like a local run, whatever this shell has set

import app as appmod
import storage

TMP = tempfile.mkdtemp()
appmod.STORE = storage.LocalStore(TMP)          # never touch the real parameters / model
client = appmod.app.test_client()

F = [p["key"] for p in appmod.DEFAULT_PARAMETERS]
TRAIN = [
    [2, 1, 8, 15, 8.5, 8.2, 1], [2, 1, 3, 6, 7.8, 7.5, 1], [1, 1, 5, 4, 8.0, 7.9, 1],
    [2, 0, 12, 22, 8.8, 8.4, 1], [2, 1, 1, 5, 7.2, 7.6, 1], [1, 1, 2, 3, 8.4, 8.1, 1],
    [0, 1, 10, 6, 8.6, 8.0, 1], [2, 1, 15, 30, 7.4, 7.0, 1],
    [0, 0, 1, 0, 5.2, 4.8, 0], [0, 1, 2, 1, 5.8, 6.0, 0], [1, 0, 0, 1, 6.0, 5.5, 0],
    [2, 1, 4, 8, 4.5, 5.0, 0], [0, 0, 6, 2, 6.2, 5.8, 0], [1, 1, 1, 2, 5.0, 6.2, 0],
    [0, 1, 0, 0, 6.8, 4.2, 0],
]
TEST = [
    ["Applicant A", 2, 1, 6, 12, 8.3, 8.0, 1], ["Applicant B", 0, 0, 1, 0, 5.5, 5.0, 0],
    ["Applicant C", 1, 1, 3, 4, 7.9, 7.7, 1], ["Applicant D", 2, 1, 2, 5, 4.8, 5.2, 0],
    ["Applicant E", 0, 1, 9, 5, 8.1, 7.8, ""],
]
train_rows = [dict(zip(F + ["Suitable"], r)) for r in TRAIN]
test_rows = [dict(zip(["Name"] + F + ["Actual"], r)) for r in TEST]

passed = 0


def check(name, resp, status, contains=None):
    global passed
    body = resp.get_json()
    assert resp.status_code == status, f"{name}: expected {status}, got {resp.status_code} {body}"
    if contains:
        assert contains.lower() in body["error"].lower(), f"{name}: error was {body['error']!r}"
    passed += 1
    print(f"PASS  {name}" + (f"  -> {body['error']}" if contains else ""))
    return body


# Error cases
check("predict before training", client.post("/api/predict", json={"rows": test_rows}), 400, "no trained model")
check("train with 9 rows", client.post("/api/train", json={"rows": train_rows[:9]}), 400, "at least 10")
check("train with 101 rows", client.post("/api/train", json={"rows": (train_rows * 7)[:101]}), 400, "at most 100")
check("train one class only", client.post("/api/train", json={"rows": [r for r in train_rows if r["Suitable"] == 1] * 2}), 400, "both classes")
bad = [dict(r) for r in train_rows]; bad[2]["Interview_Score"] = "abc"
check("train non-numeric value", client.post("/api/train", json={"rows": bad}), 400, "must be a number")
bad = [dict(r) for r in train_rows]; bad[0]["Demo_Lecture_Score"] = 12
check("train out-of-range value", client.post("/api/train", json={"rows": bad}), 400, "between")
bad = [dict(r) for r in train_rows]; del bad[4]["NET_SET_Qualified"]
check("train missing field", client.post("/api/train", json={"rows": bad}), 400, "empty")
check("train bad JSON body", client.post("/api/train", data="hello", content_type="application/json"), 400, "rows")

# Train
body = check("train on 15 sample rows", client.post("/api/train", json={"rows": train_rows}), 200)
print(f"      rows={body['rows']}  train_accuracy={body['train_accuracy']}%")
for d in body["feature_importance"]:
    print(f"      {d['label']:28s} weight {d['weight_pct']:5.1f}%  trees {d['trees_pct']:5.1f}%  importance {d['importance_pct']:5.1f}%")

# Predict
body = check("predict 5 sample rows", client.post("/api/predict", json={"rows": test_rows}), 200)
for r in body["results"]:
    print(f"      {r['name']:12s} {r['label']:13s} P(suitable)={r['probability_suitable']}%  actual={r['actual']}")
print(f"      test_accuracy={body['test_accuracy']}%  ({body['correct']}/{body['labelled']})")
bad = [dict(r) for r in test_rows]; bad[1]["Teaching_Experience_Yrs"] = ""
check("predict with empty cell", client.post("/api/predict", json={"rows": bad}), 400, "empty")
check("predict with no rows", client.post("/api/predict", json={"rows": []}), 400, "at least one")

# Templates and file upload
from openpyxl import Workbook, load_workbook

for kind in ("train", "test"):
    r = client.get(f"/template/{kind}.xlsx")
    assert r.status_code == 200 and r.data[:2] == b"PK", kind
    wb = load_workbook(io.BytesIO(r.data))
    assert wb.sheetnames[1] == "Instructions"
    heads = [c.value for c in wb.worksheets[0][1]]
    assert heads[1] == "Highest Qualification", heads
    r = client.get(f"/template/{kind}.csv")
    assert r.status_code == 200 and b"Interview Score" in r.data, kind
print("PASS  templates download (xlsx + csv, train + test)")
passed += 1

QUAL = ["Master's", "PhD pursuing", "PhD awarded"]


def xlsx_file(header, rows, name="data.xlsx"):
    wb = Workbook(); ws = wb.active; ws.append(header)
    for r in rows:
        ws.append(r)
    buf = io.BytesIO(); wb.save(buf); buf.seek(0)
    return (buf, name)


def upload(kind, fileobj):
    return client.post(f"/api/upload/{kind}", data={"file": fileobj}, content_type="multipart/form-data")


TRAIN_HEAD = ["Applicant Name", "Highest Qualification", "NET/SET Qualified", "Teaching Experience (Years)",
              "Research Publications", "Demo Lecture Score", "Interview Score", "Outcome"]
labelled = [[f"P{i}", QUAL[r[0]], "Yes" if r[1] else "No", *r[2:6], "Suitable" if r[6] else "Not Suitable"]
            for i, r in enumerate(TRAIN)]
labelled.insert(3, [None] * 8)  # blank line in the middle is skipped
body = check("upload train xlsx (labels)", upload("train", xlsx_file(TRAIN_HEAD, labelled)), 200)
assert body["count"] == 15 and body["rows"][0]["Highest_Qualification"] == 2 and body["rows"][0]["Suitable"] == 1
check("train on uploaded rows", client.post("/api/train", json={"rows": body["rows"]}), 200)

csv_text = ",".join(TRAIN_HEAD) + "\n" + "\n".join(",".join(str(x) for x in [""] + r) for r in TRAIN)
body = check("upload train csv (codes)", upload("train", (io.BytesIO(csv_text.encode("utf-8-sig")), "t.csv")), 200)
assert body["count"] == 15

bad = [list(r) for r in labelled]; bad[5][1] = "Bachelor"
check("upload unknown label", upload("train", xlsx_file(TRAIN_HEAD, bad)), 400, "excel row 7")
bad = [list(r) for r in labelled]; bad[0][6] = 11
check("upload out of range", upload("train", xlsx_file(TRAIN_HEAD, bad)), 400, "excel row 2")
check("upload missing column", upload("train", xlsx_file(TRAIN_HEAD[:-1], [r[:-1] for r in labelled])), 400, "outcome")
check("upload too many train rows", upload("train", xlsx_file(TRAIN_HEAD, labelled * 7)), 400, "at most 100")
check("upload wrong type", upload("train", (io.BytesIO(b"hello"), "x.txt")), 400, ".xlsx")
check("upload no file", client.post("/api/upload/train", data={}, content_type="multipart/form-data"), 400, "choose")

TEST_HEAD = TRAIN_HEAD[:-1] + ["Actual Outcome (optional)"]
bulk = [[f"Bulk {i}", QUAL[i % 3], "Yes" if i % 2 else "No", i % 20, i % 30, 4 + i % 6, 4 + (i * 7) % 6,
         ["Suitable", "Not Suitable", None][i % 3]] for i in range(300)]
body = check("upload test xlsx (300 rows)", upload("test", xlsx_file(TEST_HEAD, bulk)), 200)
assert body["count"] == 300 and body["rows"][2]["Actual"] == ""
pred = check("predict 300 uploaded rows", client.post("/api/predict", json={"rows": body["rows"]}), 200)
assert len(pred["results"]) == 300 and pred["labelled"] == 200
print(f"      bulk test_accuracy={pred['test_accuracy']}%")

# Model status, reload training data, clear and retrain
client.post("/api/train", json={"rows": train_rows})
info = client.get("/api/model").get_json()
assert info["exists"] and info["rows"] == 15 and len(info["training_rows"]) == 15 and info["trained_at"], info
assert info["training_rows"][0]["Highest_Qualification"] == 2 and info["training_rows"][0]["Suitable"] == 1
print("PASS  model status returns the 15 stored training rows")
passed += 1
updated = info["training_rows"] + [dict(zip(F + ["Suitable"], [2, 1, 7, 10, 8.0, 8.3, 1]))]
body = check("retrain with loaded rows + 1 new row", client.post("/api/train", json={"rows": updated}), 200)
assert body["rows"] == 16 and client.get("/api/model").get_json()["rows"] == 16
body = check("clear trained model", client.post("/api/model/clear", json={}), 200)
assert body["cleared"] and not os.path.exists(os.path.join(TMP, "faculty_model.pkl"))
assert not os.path.exists(os.path.join(TMP, "faculty_model.json"))
assert client.get("/api/model").get_json()["exists"] is False
check("predict after clearing", client.post("/api/predict", json={"rows": test_rows}), 400, "no trained model")
body = check("clear when no model", client.post("/api/model/clear", json={}), 200)
assert body["cleared"] is False

# ---------------------------------------------------------------------------
# Run-time parameters, weights and admin password
# ---------------------------------------------------------------------------
client.post("/api/train", json={"rows": train_rows})          # a model trained on the defaults
defaults = client.get("/api/params").get_json()["parameters"]


def save_params(params):
    return client.post("/api/admin/params", json={"parameters": params})


st = client.get("/api/admin/status").get_json()
assert st["password_set"] is False and st["logged_in"] is False
check("save parameters without login", save_params(defaults), 401, "login required")
check("admin password too short", client.post("/api/admin/setup", json={"password": "abc"}), 400, "at least 6")
check("create admin password", client.post("/api/admin/setup", json={"password": "hr-admin-1"}), 200)
check("create password twice", client.post("/api/admin/setup", json={"password": "another1"}), 409, "already set")
client.post("/api/admin/logout")
check("login wrong password", client.post("/api/admin/login", json={"password": "nope123"}), 401, "wrong password")
check("login", client.post("/api/admin/login", json={"password": "hr-admin-1"}), 200)


def with_extra(extra):
    return [dict(p) for p in defaults] + [extra]


num = {"type": "number", "min": 0, "max": 10, "decimals": 1, "weight": 10}
check("protected: Candidate Age", save_params(with_extra({"label": "Candidate Age", **num})), 400, "protected")
check("protected: Gender", save_params(with_extra({"label": "Gender", "type": "choice", "choices": "M, F", "weight": 5})), 400, "protected")
check("protected: Marital Status", save_params(with_extra({"label": "Marital Status", **num})), 400, "protected")
check("reserved name Outcome", save_params(with_extra({"label": "Outcome", **num})), 400, "reserved")
check("duplicate name", save_params(with_extra({"label": "interview score", **num})), 400, "already has this name")
check("min not below max", save_params(with_extra({"label": "Skill", **num, "min": 5, "max": 5})), 400, "minimum must be less")
check("choice with one option", save_params(with_extra({"label": "Skill", "type": "choice", "choices": "Good", "weight": 5})), 400, "between 2 and 10")
check("weight above 100", save_params(with_extra({"label": "Skill", **num, "weight": 150})), 400, "between 0 and 100")
check("all weights zero", save_params([{**p, "weight": 0} for p in defaults]), 400, "above 0")
assert client.get("/api/params").get_json()["parameters"] == defaults  # nothing saved by failed attempts

# Add a choice parameter, switch NET/SET off (weight 0)
new = [dict(p) for p in defaults]
new[1]["weight"] = 0
new.append({"label": "Subject Knowledge", "type": "choice", "choices": "Poor, Average, Good, Excellent", "weight": 20})
body = check("save: add 'Subject Knowledge', NET/SET weight 0", save_params(new), 200)
assert body["model_status"] == "stale"
saved = body["parameters"]
assert saved[-1]["key"] == "Subject_Knowledge" and saved[-1]["choices"] == ["Poor", "Average", "Good", "Excellent"]
params = client.get("/api/params").get_json()
active_keys = [p["key"] for p in params["active"]]
assert "NET_SET_Qualified" not in active_keys and "Subject_Knowledge" in active_keys
assert abs(sum(params["weight_shares"].values()) - 100) < 0.5
print("PASS  parameter config saved; NET/SET inactive; shares sum to 100%")
passed += 1

check("predict with out-of-date model", client.post("/api/predict", json={"rows": test_rows}), 400, "out of date")
info = client.get("/api/model").get_json()
assert info["status"] == "stale" and len(info["training_rows"]) == 15

r = client.get("/template/train.xlsx")
wb = load_workbook(io.BytesIO(r.data))
heads = [c.value for c in wb.worksheets[0][1]]
assert "Subject Knowledge" in heads and "NET/SET Qualified" not in heads, heads
lists = [dv.formula1 for dv in wb.worksheets[0].data_validations.dataValidation if dv.type == "list"]
assert '"Poor,Average,Good,Excellent"' in lists, lists
print("PASS  template follows new parameters (dropdown for Subject Knowledge)")
passed += 1

check("retrain with old rows lacks new column", client.post("/api/train", json={"rows": info["training_rows"]}), 400, "'subject knowledge' is empty")
knowledge = [3, 2, 2, 3, 2, 3, 2, 1, 0, 1, 0, 1, 0, 1, 2]
updated = [{**row, "Subject_Knowledge": k} for row, k in zip(info["training_rows"], knowledge)]
body = check("retrain with new column filled", client.post("/api/train", json={"rows": updated}), 200)
labels = [d["label"] for d in body["feature_importance"]]
assert "Subject Knowledge" in labels and "NET/SET Qualified" not in labels
assert client.get("/api/model").get_json()["status"] == "ok"
new_test = [{**row, "Subject_Knowledge": k} for row, k in zip(test_rows, [3, 0, 2, 1, 2])]
body = check("predict with new parameters", client.post("/api/predict", json={"rows": new_test}), 200)
for r in body["results"]:
    print(f"      {r['name']:12s} {r['label']:13s} P(suitable)={r['probability_suitable']}%")

hdr = ["Applicant Name", "Highest Qualification", "Teaching Experience (Years)", "Research Publications",
       "Demo Lecture Score", "Interview Score", "Subject Knowledge"]
csv_text = ",".join(hdr) + "\nZ,PhD awarded,4,6,8,8,Good\n"
body = check("upload csv with new choice label", upload("test", (io.BytesIO(csv_text.encode()), "a.csv")), 200)
assert body["rows"][0]["Subject_Knowledge"] == 2 and "NET_SET_Qualified" not in body["rows"][0]
bad = csv_text.replace("Good", "Brilliant")
check("upload unknown choice label", upload("test", (io.BytesIO(bad.encode()), "a.csv")), 400, "Poor, Average, Good, Excellent")

# Weights steer the forest: a heavily weighted parameter sits in far more trees.
heavy = [dict(p) for p in saved]
for p in heavy:
    p["weight"] = 80 if p["key"] == "Interview_Score" else (0 if p["key"] == "NET_SET_Qualified" else 5)
check("save heavy weight on Interview Score", save_params(heavy), 200)
body = check("train with heavy Interview weight", client.post("/api/train", json={"rows": updated}), 200)
trees = {d["key"]: d["trees_pct"] for d in body["feature_importance"]}
assert trees["Interview_Score"] > 90 and all(v < trees["Interview_Score"] / 2 for k, v in trees.items() if k != "Interview_Score"), trees
print(f"PASS  weight steers trees: Interview in {trees['Interview_Score']}% of trees, others {sorted(v for k, v in trees.items() if k != 'Interview_Score')}")
passed += 1

body = check("reset to defaults", client.post("/api/admin/params", json={"reset": True}), 200)
assert body["parameters"] == defaults and body["model_status"] == "stale"

check("change password: wrong current", client.post("/api/admin/password", json={"current": "x", "new": "newpass1"}), 401, "wrong")
check("change password", client.post("/api/admin/password", json={"current": "hr-admin-1", "new": "newpass1"}), 200)
client.post("/api/admin/logout")
check("save after logout", save_params(defaults), 401, "login required")
check("login with new password", client.post("/api/admin/login", json={"password": "newpass1"}), 200)

# Generated sample rows follow the current parameters
s = client.get("/api/sample/train?n=50").get_json()
assert s["count"] == 50 and {r["Suitable"] for r in s["rows"]} == {0, 1}
assert abs(sum(r["Suitable"] for r in s["rows"]) - 25) <= 1
body = check("train on 50 generated sample rows (defaults)", client.post("/api/train", json={"rows": s["rows"]}), 200)
print(f"      train_accuracy={body['train_accuracy']}%")
t = client.get("/api/sample/test?n=40").get_json()
assert t["count"] == 40 and all(r["Name"].startswith("Sample Applicant") for r in t["rows"])
body = check("predict 40 generated test rows", client.post("/api/predict", json={"rows": t["rows"]}), 200)
print(f"      test_accuracy={body['test_accuracy']}% on {body['labelled']} rows with a known outcome")

custom = [dict(p) for p in defaults]
custom[1]["weight"] = 0
custom.append({"label": "Subject Knowledge", "type": "choice", "choices": "Poor, Average, Good, Excellent", "weight": 30})
custom.append({"label": "Written Test Marks", "type": "number", "min": 0, "max": 50, "decimals": 0, "weight": 20})
check("save custom parameters", save_params(custom), 200)
s = client.get("/api/sample/train?n=50").get_json()
keys = set(s["rows"][0])
assert {"Subject_Knowledge", "Written_Test_Marks", "Suitable"} <= keys and "NET_SET_Qualified" not in keys, keys
assert all(r["Subject_Knowledge"] in (0, 1, 2, 3) and 0 <= r["Written_Test_Marks"] <= 50
           and r["Written_Test_Marks"] == int(r["Written_Test_Marks"]) for r in s["rows"])
s["rows"][0]["Interview_Score"] = 9.9          # values can be modified before training
body = check("train on 50 generated rows (custom parameters)", client.post("/api/train", json={"rows": s["rows"]}), 200)
print(f"      train_accuracy={body['train_accuracy']}%  rows={body['rows']}")
t = client.get("/api/sample/test?n=40").get_json()
body = check("predict generated test rows (custom parameters)", client.post("/api/predict", json={"rows": t["rows"]}), 200)
print(f"      test_accuracy={body['test_accuracy']}% on {body['labelled']} rows")
check("sample n too large", client.get("/api/sample/train?n=500"), 400, "between 10 and 100")
check("sample n not a number", client.get("/api/sample/train?n=abc"), 400, "whole number")

# Campus profile drives sample data; sample outcomes follow the weighted-score rule exactly
campus = {"total_faculty": 200, "masters": 90, "phd_pursuing": 50, "phd_completed": 40,
          "avg_publications": 6, "avg_experience": 8, "qual_key": "Highest_Qualification",
          "pubs_key": "Research_Publications", "exp_key": "Teaching_Experience_Yrs"}
client.post("/api/admin/logout")
check("campus save without login", client.post("/api/admin/campus", json=campus), 401, "login required")
client.post("/api/admin/login", json={"password": "newpass1"})
check("campus counts above total", client.post("/api/admin/campus", json={**campus, "total_faculty": 100}), 400, "more than the total")
check("campus negative average", client.post("/api/admin/campus", json={**campus, "avg_experience": -1}), 400, "between 0 and 60")
check("campus qualification link must be 3-choice", client.post("/api/admin/campus", json={**campus, "qual_key": "Subject_Knowledge"}), 400, "exactly 3 choices")
check("campus publications link must be number", client.post("/api/admin/campus", json={**campus, "pubs_key": "Highest_Qualification"}), 400, "number parameter")
body = check("save campus profile", client.post("/api/admin/campus", json=campus), 200)
bench = body["benchmark"]

active = client.get("/api/params").get_json()["active"]
shares = appmod.weight_shares(active)
expected = 0.0
for p in active:   # benchmark = score of an average current faculty member
    if p["key"] == "Highest_Qualification":
        b = (50 * 1 + 40 * 2) / 180 / 2
    elif p["key"] == "Research_Publications":
        b = 6 / 100
    elif p["key"] == "Teaching_Experience_Yrs":
        b = 8 / 40
    else:
        b = 0.5
    expected += shares[p["key"]] * b
assert abs(bench - expected) < 0.06, (bench, expected)
assert client.get("/api/params").get_json()["benchmark"] == bench and not client.get("/api/params").get_json()["campus"]["is_default"]
print(f"PASS  campus benchmark = {bench} (average faculty member's weighted score)")
passed += 1

for seed in range(5):
    s = client.get(f"/api/sample/train?n=50&seed={seed}").get_json()
    assert s["benchmark"] == bench and s["count"] == 50 and not s["campus_is_default"]
    wrong = [r for r in s["rows"] if r["Suitable"] != int(appmod.weighted_score(r, active) >= bench)]
    assert not wrong, wrong[:2]
    assert abs(sum(r["Suitable"] for r in s["rows"]) - 25) <= 1
print("PASS  every sample outcome = (weighted score >= benchmark), 5 x 50 rows, ~50/50 mix")
passed += 1

big = client.get("/api/sample/test?n=1000&seed=7").get_json()["rows"]
mix = [sum(r["Highest_Qualification"] == c for r in big) / 10 for c in (0, 1, 2)]
avg_pubs = sum(r["Research_Publications"] for r in big) / len(big)
avg_exp = sum(r["Teaching_Experience_Yrs"] for r in big) / len(big)
assert abs(mix[0] - 50) < 6 and abs(mix[1] - 27.8) < 6 and abs(mix[2] - 22.2) < 6, mix
assert 4.5 < avg_pubs < 7.5 and 6.5 < avg_exp < 9.5, (avg_pubs, avg_exp)
print(f"PASS  samples follow campus: qual mix {mix}% (campus 50/27.8/22.2), avg pubs {avg_pubs:.1f} (6), avg exp {avg_exp:.1f} (8)")
passed += 1
labelled_rows = [r for r in big if r["Actual"] != ""]
assert all(r["Actual"] == int(appmod.weighted_score(r, active) >= bench) for r in labelled_rows)

s = client.get("/api/sample/train?n=50&seed=1").get_json()
body = check("train on campus-based samples", client.post("/api/train", json={"rows": s["rows"]}), 200)
t = client.get("/api/sample/test?n=200&seed=2").get_json()
body = check("predict campus-based test samples", client.post("/api/predict", json={"rows": t["rows"]}), 200)
print(f"      train_accuracy={client.get('/api/model').get_json()['train_accuracy']}%  test_accuracy={body['test_accuracy']}% on {body['labelled']} rows")

# Pages
for p in ["/parameters"]:
    assert client.get(p).status_code == 200, p
for p in ["/", "/train", "/test"]:
    assert client.get(p).status_code == 200, p
print("PASS  pages / /train /test load")
passed += 1
assert client.get("/static/common.js").status_code == 200 and client.get("/static/style.css").status_code == 200
print("PASS  static files served from public/static")
passed += 1

# ---------------------------------------------------------------------------
# Every API error is JSON, never an HTML 500 page
# ---------------------------------------------------------------------------
check("unknown API route -> JSON 404", client.get("/api/does-not-exist"), 404, "not found")
check("wrong method -> JSON 405", client.get("/api/train"), 405, "method not allowed")
real_shares = appmod.weight_shares
appmod.weight_shares = lambda *_: (_ for _ in ()).throw(RuntimeError("simulated crash"))
check("unexpected exception -> JSON 500 with the cause", client.get("/api/params"), 500, "RuntimeError: simulated crash")
appmod.weight_shares = real_shares
r = client.post("/api/train", data="{not json", content_type="application/json")
assert r.is_json and r.status_code == 400
print("PASS  malformed JSON body -> JSON 400")
passed += 1

# ---------------------------------------------------------------------------
# Local: an old parameters.json holding the password hash is migrated out of it
# ---------------------------------------------------------------------------
MIG = tempfile.mkdtemp()
with open(os.path.join(MIG, "parameters.json"), "w", encoding="utf-8") as f:
    json.dump({"parameters": appmod.DEFAULT_PARAMETERS,
               "admin_password_hash": appmod.generate_password_hash("legacy-pw")}, f)
appmod.STORE = storage.LocalStore(MIG)
appmod.load_config()
with open(os.path.join(MIG, "parameters.json"), encoding="utf-8") as f:
    assert "admin_password_hash" not in json.load(f)
assert os.path.exists(os.path.join(MIG, ".admin_password.json"))
check("login after migrating hash out of parameters.json", client.post("/api/admin/login", json={"password": "legacy-pw"}), 200)
client.post("/api/admin/logout")

# ---------------------------------------------------------------------------
# Upstash Redis backend, against a fake Upstash REST server
# ---------------------------------------------------------------------------
FAKE_DB, TOKEN = {}, "test-token"


class FakeUpstash(BaseHTTPRequestHandler):
    def do_POST(self):
        cmd = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self._send(401, {"error": "Unauthorized"})
        op, key = cmd[0].upper(), cmd[1]
        if op == "SET":
            FAKE_DB[key] = cmd[2]; result = "OK"
        elif op == "GET":
            result = FAKE_DB.get(key)
        elif op == "DEL":
            result = int(FAKE_DB.pop(key, None) is not None)
        else:
            return self._send(400, {"error": f"unknown command {op}"})
        self._send(200, {"result": result})

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstash)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{server.server_port}"

os.environ.update(KV_REST_API_URL=URL, KV_REST_API_TOKEN=TOKEN)
assert isinstance(storage.make_store(TMP), storage.RedisStore)          # env vars select Redis
for k in ("KV_REST_API_URL", "KV_REST_API_TOKEN"):
    os.environ.pop(k)
os.environ.update(UPSTASH_REDIS_REST_URL=URL, UPSTASH_REDIS_REST_TOKEN=TOKEN)
assert isinstance(storage.make_store(TMP), storage.RedisStore)          # so do the Upstash names
for k in ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"):
    os.environ.pop(k)
appmod.STORE = storage.RedisStore(URL, TOKEN)
print("PASS  KV_REST_API_* and UPSTASH_REDIS_REST_* both select the Redis backend")
passed += 1

params = client.get("/api/params").get_json()
assert [p["key"] for p in params["parameters"]] == [p["key"] for p in appmod._read_seed_config()["parameters"]]
print("PASS  empty Redis starts from the committed parameters.json (its password hash ignored)")
passed += 1

os.environ["ADMIN_PASSWORD"] = "initial-pw-1"
assert client.get("/api/admin/status").get_json()["password_set"] is True
check("Redis: login with ADMIN_PASSWORD", client.post("/api/admin/login", json={"password": "initial-pw-1"}), 200)
check("Redis: change password", client.post("/api/admin/password", json={"current": "initial-pw-1", "new": "changed-pw-2"}), 200)
stored = json.loads(storage.base64.b64decode(FAKE_DB["facultyfit:admin"]))
assert stored["password_hash"].startswith(("scrypt:", "pbkdf2:")) and "changed-pw-2" not in json.dumps(stored)
client.post("/api/admin/logout")
check("Redis: old ADMIN_PASSWORD no longer works", client.post("/api/admin/login", json={"password": "initial-pw-1"}), 401, "wrong")
check("Redis: new password works", client.post("/api/admin/login", json={"password": "changed-pw-2"}), 200)
check("Redis: save parameters", save_params(defaults), 200)
assert json.loads(storage.base64.b64decode(FAKE_DB["facultyfit:config"]))["parameters"] == defaults

s = client.get("/api/sample/train?n=100&seed=3").get_json()
body = check("Redis: train 100 rows", client.post("/api/train", json={"rows": s["rows"]}), 200)
model_bytes = len(storage.base64.b64decode(FAKE_DB["facultyfit:model"]))
assert model_bytes < 2_000_000, model_bytes
print(f"      stored model size {model_bytes / 1024:.0f} KB (compressed)")
appmod._model_cache.update(version=None, bundle=None)          # like a fresh serverless instance
t = client.get("/api/sample/test?n=50&seed=4").get_json()
body = check("Redis: predict on a fresh instance (model loaded from Redis)", client.post("/api/predict", json={"rows": t["rows"]}), 200)
assert client.get("/api/model").get_json()["status"] == "ok"
check("Redis: clear model", client.post("/api/model/clear", json={}), 200)
assert "facultyfit:model" not in FAKE_DB and "facultyfit:model_meta" not in FAKE_DB
client.post("/api/admin/logout")

appmod.STORE = storage.RedisStore(URL, "wrong-token")
check("Redis: bad token -> clear JSON error", client.get("/api/params"), 503, "rejected the credentials")
appmod.STORE = storage.RedisStore("http://127.0.0.1:9", TOKEN, timeout=3)
check("Redis: unreachable -> clear JSON error", client.get("/api/model"), 503, "could not reach upstash")
r = client.get("/")
assert r.status_code == 503 and b"Could not reach Upstash" in r.data and r.content_type.startswith("text/html")
print("PASS  page shows the storage problem as a readable HTML message")
passed += 1
server.shutdown()

# ---------------------------------------------------------------------------
# Simulated Vercel: read-only file system, missing settings
# ---------------------------------------------------------------------------
real_on_vercel = appmod.on_vercel
appmod.on_vercel = lambda: True
appmod.STORE = storage.ReadOnlyStore()
os.environ.pop("ADMIN_PASSWORD", None)
s = client.get("/api/sample/train?n=20&seed=5").get_json()
check("Vercel without Redis: train -> JSON 503 explaining storage", client.post("/api/train", json={"rows": s["rows"]}), 503, "Upstash Redis")
check("Vercel: first visitor cannot pick the admin password", client.post("/api/admin/setup", json={"password": "hacker123"}), 403, "ADMIN_PASSWORD")
problems = client.get("/api/admin/status").get_json()["problems"]
assert any("Persistent storage" in p for p in problems) and any("ADMIN_PASSWORD" in p for p in problems), problems
appmod.SECRET_KEY_OK = False
check("Vercel without SECRET_KEY: login -> JSON 503", client.post("/api/admin/login", json={"password": "x"}), 503, "SECRET_KEY")
check("Vercel without SECRET_KEY: password change -> JSON 503", client.post("/api/admin/password", json={"current": "a", "new": "bbbbbb"}), 503, "SECRET_KEY")
assert any("SECRET_KEY" in p for p in client.get("/api/admin/status").get_json()["problems"])
r = client.get("/")
assert r.status_code == 200 and b"SECRET_KEY" in r.data and b"Upstash" in r.data
print("PASS  Home page lists the missing Vercel settings")
passed += 1
appmod.SECRET_KEY_OK = True
appmod.on_vercel = real_on_vercel

os.environ["VERCEL"] = "1"
import importlib
os.environ.pop("SECRET_KEY", None)
fresh = importlib.reload(appmod)
assert fresh.SECRET_KEY_OK is False and isinstance(fresh.STORE, storage.ReadOnlyStore)
os.environ["SECRET_KEY"] = "x" * 40
fresh = importlib.reload(appmod)
assert fresh.SECRET_KEY_OK is True and fresh.app.secret_key == "x" * 40 and fresh.app.config["SESSION_COOKIE_SECURE"]
for k in ("VERCEL", "SECRET_KEY"):
    os.environ.pop(k)
print("PASS  on Vercel: SECRET_KEY read from env; missing -> flagged; secure cookies")
passed += 1

print(f"\nAll {passed} checks passed.")
