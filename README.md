# Faculty Suitability Recommender

A small Flask + scikit-learn (Random Forest) web app that gives HR a **recommendation**
on whether a new Assistant Professor applicant is suitable.
**Recommendation only - final decision by HR panel.**

The selection parameters and their weights are set at run time by an admin on the
**Parameters** page (stored in `parameters.json`). The defaults are: Highest Qualification,
NET/SET Qualified, Teaching Experience, Research Publications, Demo Lecture Score and
Interview Score. Parameters named after gender, age, religion, caste, marital status or
similar characteristics are refused.

### How weights work

The model is a weight-steered random forest (`forest.py`): 300 decision trees, each given
half of the active parameters, picked with probability proportional to their weight. A
high-weight parameter sits in more trees and so has more say; the trees still learn the
actual decision pattern from HR's past outcomes. Weight 0 switches a parameter off.
Changing any parameter or weight makes the saved model out of date. Predictions are
blocked until it is retrained.

### Admin password

Locally, the first visit to `/parameters` asks you to create the admin password. It is stored
hashed in `.admin_password.json` (git-ignored, never in `parameters.json`). If it is forgotten,
stop the app, delete `.admin_password.json`, and start the app again. On Vercel the first
password comes from the `ADMIN_PASSWORD` environment variable (see below).

## Run (Windows, PowerShell)

```powershell
cd D:\Faculty_Rec
.\condaenv\python.exe app.py
```

`condaenv` is a conda-forge environment. It is used because Windows Smart App Control blocks the
pip-installed SciPy DLLs (`An Application Control policy has blocked this file`). To recreate it:

```powershell
conda create -p .\condaenv -c conda-forge --override-channels python=3.12 flask scikit-learn pandas joblib openpyxl
```

Open **http://127.0.0.1:5000**. The first start on Windows can take up to 90 seconds.
Stop the server with `Ctrl+C`.

## Use

0. **Parameters** (`/parameters`, admin): add or remove parameters (Number with min/max, or
   Choice listed lowest to highest), set weights, and save. Then retrain.
1. **Train** (`/train`)
   - *Upload:* download the Excel (.xlsx) or CSV template, fill 10-100 past applicants with the HR
     panel's outcome, and upload it. The rows load into the table so you can review or edit them.
   - *Manual:* click *+ Add row* and type the data in.
   - *Sample:* enter a number (default 50) and click *Load sample rows*. Rows are drawn from the
     **campus profile** (Parameters page: faculty counts by qualification, average publications,
     average experience) and labelled by one exact rule: Suitable when the weighted score is at
     least the score of an average current faculty member. Edit any value before training.
   - The *Weighted score* column (0-100) updates live: each value scaled 0-1 x its weight share;
     green = at/above the campus pass mark, red = below.
   - Click *Train model*. The model is saved to `faculty_model.pkl`.
2. **Test** (`/test`)
   - *Bulk:* download the testing template, fill up to 1000 applicants, then *Upload & predict*.
     Use *Download results (CSV)* to save the recommendations.
   - *Single:* click *+ Add single applicant*, fill the row, then *Predict*.
   - Fill the optional *Actual Outcome* column to see test accuracy.

Templates accept labels (Master's / PhD pursuing / PhD awarded, Yes / No, Suitable / Not Suitable)
or the numeric codes. Upload errors name the Excel row and column to fix.

## API

- `GET /api/sample/train?n=50`, `/api/sample/test?n=10` - generated demo rows for the current parameters.
- `GET /api/params` - all parameters, the active ones (weight > 0) and their weight shares.
- `POST /api/admin/setup | login | logout | password` - admin password (session cookie).
- `POST /api/admin/campus` - campus profile for sample data; admin only.
- `POST /api/admin/params` - `{"parameters": [...]}` or `{"reset": true}`; admin only.
- `GET /api/model` - model status (`none` / `ok` / `stale` / `unreadable`) and its training rows.
- `POST /api/model/clear` - delete the saved model.

Feature keys in the row JSON below are the parameter keys from `/api/params` (the defaults are shown).

- `POST /api/train` - `{"rows": [{"Highest_Qualification": 2, "NET_SET_Qualified": 1, "Teaching_Experience_Yrs": 5, "Research_Publications": 8, "Demo_Lecture_Score": 8.1, "Interview_Score": 7.9, "Suitable": 1}, ...]}` (10-100 rows, both classes).
- `GET /template/train.xlsx`, `/template/train.csv`, `/template/test.xlsx`, `/template/test.csv` - blank templates.
- `POST /api/upload/train` or `/api/upload/test` - multipart field `file` (.xlsx or .csv); returns `{"rows": [...]}` ready for train/predict.
- `POST /api/predict` - `{"rows": [{"Name": "...", <6 features>, "Actual": 1 | 0 | ""}, ...]}`.

## Tests

```powershell
python test_api.py
```

Runs the API through Flask's test client (uses a temporary model file).

## Deploy to Vercel

The app runs unchanged locally (state in local files) and on Vercel (state in Upstash Redis,
secrets in environment variables). Vercel's file system is read-only, so the app never writes
files there.

| Setting | Where | Purpose |
|---|---|---|
| Upstash Redis (adds `KV_REST_API_URL`, `KV_REST_API_TOKEN`) | Vercel > Project > Storage | Stores parameters, campus profile, password hash and the trained model |
| `SECRET_KEY` | Environment Variables (Sensitive) | Signs the admin login cookie; long random value |
| `ADMIN_PASSWORD` | Environment Variables (Sensitive) | First admin password. After it is changed in the app, the stored (hashed) one is used |
| `STORAGE_PREFIX` (optional) | Environment Variables | Key prefix in Redis, default `facultyfit:` |

- An empty Redis store starts with the parameters in the committed `parameters.json` (which
  holds no secrets).
- Forgot the admin password on Vercel: in the Upstash data browser delete the key
  `facultyfit:admin`; `ADMIN_PASSWORD` works again.
- Static files are in `public/static` (served by Vercel's CDN; Flask serves them locally).
- Bundle: about 200 MB unpacked (limit 500 MB); pandas is not used.
