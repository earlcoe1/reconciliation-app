from __future__ import annotations

import html
import os
import traceback
from pathlib import Path
from uuid import uuid4

import pandas as pd
from flask import Flask, render_template_string, request, redirect, url_for, flash, send_file
from werkzeug.utils import secure_filename

# ---------------------------------------------------
# BASE CONFIGURATION
# ---------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"
ALLOWED_EXTENSIONS = {"xlsx", "xls"}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key-change-me")
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

# ---------------------------------------------------
# SAFE IMPORTS
# ---------------------------------------------------
IMPORT_ERRORS = []

try:
    print("Importing gl_normalization...")
    from gl_normalization import process_gl_file
    print("gl_normalization imported successfully.")
except Exception as exc:
    process_gl_file = None
    IMPORT_ERRORS.append(f"Failed to import process_gl_file from gl_normalization: {exc}")
    print(traceback.format_exc())

try:
    print("Importing reconciliation_engine...")
    from reconciliation_engine import run_reconciliation
    print("reconciliation_engine imported successfully.")
except Exception as exc:
    run_reconciliation = None
    IMPORT_ERRORS.append(f"Failed to import run_reconciliation from reconciliation_engine: {exc}")
    print(traceback.format_exc())

# ---------------------------------------------------
# MEMORY STORE FOR LAST RUN
# ---------------------------------------------------
LAST_RUN = {
    "output_file": None,
    "summary": None,
    "controls": None,
    "stats": None,
    "matched_preview": [],
    "matched_with_exceptions_preview": [],
    "unmatched_debits_preview": [],
    "unmatched_credits_preview": [],
    "exceptions_preview": [],
    "transaction_status_preview": [],
    "error_details": None,
}

# ---------------------------------------------------
# HELPERS
# ---------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def df_to_records(df: pd.DataFrame | None, n: int = 25) -> list[dict]:
    if df is None or df.empty:
        return []

    preview = df.head(n).copy()

    for col in preview.columns:
        if pd.api.types.is_datetime64_any_dtype(preview[col]):
            preview[col] = preview[col].dt.strftime("%Y-%m-%d")

    preview = preview.fillna("")
    return preview.to_dict(orient="records")


def safe_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


# ---------------------------------------------------
# ROUTES
# ---------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template_string(
        TEMPLATE,
        summary=LAST_RUN.get("summary"),
        controls=LAST_RUN.get("controls"),
        stats=LAST_RUN.get("stats"),
        matched_preview=LAST_RUN.get("matched_preview") or [],
        matched_with_exceptions_preview=LAST_RUN.get("matched_with_exceptions_preview") or [],
        unmatched_debits_preview=LAST_RUN.get("unmatched_debits_preview") or [],
        unmatched_credits_preview=LAST_RUN.get("unmatched_credits_preview") or [],
        exceptions_preview=LAST_RUN.get("exceptions_preview") or [],
        transaction_status_preview=LAST_RUN.get("transaction_status_preview") or [],
        output_file=LAST_RUN.get("output_file"),
        import_errors=IMPORT_ERRORS,
        error_details=LAST_RUN.get("error_details"),
    )


@app.route("/process", methods=["POST"])
def process_file():
    LAST_RUN["error_details"] = None

    if process_gl_file is None or run_reconciliation is None:
        flash("Application modules failed to load. Please check gl_normalization.py and reconciliation_engine.py.", "danger")
        LAST_RUN["error_details"] = "\n".join(IMPORT_ERRORS)
        return redirect(url_for("index"))

    uploaded_file = request.files.get("gl_file")
    sheet_name = (request.form.get("sheet_name") or "GL STATEMENT - NEW").strip()
    date_from = (request.form.get("date_from") or "").strip()
    date_to = (request.form.get("date_to") or "").strip()

    if not uploaded_file or uploaded_file.filename == "":
        flash("Please choose a GL Excel file.", "danger")
        return redirect(url_for("index"))

    if not allowed_file(uploaded_file.filename):
        flash("Only Excel files (.xlsx, .xls) are allowed.", "danger")
        return redirect(url_for("index"))

    safe_name = secure_filename(uploaded_file.filename)
    run_id = uuid4().hex[:8]
    saved_path = UPLOAD_FOLDER / f"{run_id}_{safe_name}"
    output_path = OUTPUT_FOLDER / f"reconciliation_output_{run_id}.xlsx"

    try:
        uploaded_file.save(saved_path)

        normalized = process_gl_file(
            file_path=saved_path,
            sheet_name=sheet_name,
            export_excel=False,
        )

        if not isinstance(normalized, dict):
            raise ValueError("process_gl_file() must return a dictionary.")

        if "cleaned_df" not in normalized:
            raise KeyError("process_gl_file() result does not contain 'cleaned_df'.")

        filtered_df = normalized["cleaned_df"].copy()

        if filtered_df.empty:
            raise ValueError("The cleaned dataframe is empty. Please check the uploaded GL file and sheet name.")

        if "transaction_date" not in filtered_df.columns:
            raise KeyError("The cleaned dataframe does not contain 'transaction_date' column.")

        filtered_df["transaction_date"] = safe_datetime(filtered_df["transaction_date"])

        if date_from:
            start_date = pd.to_datetime(date_from, errors="coerce")
            if pd.notna(start_date):
                filtered_df = filtered_df[
                    filtered_df["transaction_date"].dt.date >= start_date.date()
                ]

        if date_to:
            end_date = pd.to_datetime(date_to, errors="coerce")
            if pd.notna(end_date):
                filtered_df = filtered_df[
                    filtered_df["transaction_date"].dt.date <= end_date.date()
                ]

        controls = normalized.get("controls") or {}

        reconciliation = run_reconciliation(
            df=filtered_df,
            export_excel=True,
            output_path=output_path,
            opening_balance=controls.get("opening_balance", 0.0),
            closing_balance=controls.get("closing_balance_header", 0.0),
            proof_as_of_date=date_to or None,
        )

        if not isinstance(reconciliation, dict):
            raise ValueError("run_reconciliation() must return a dictionary.")

        LAST_RUN["output_file"] = str(output_path)
        LAST_RUN["summary"] = reconciliation.get("summary")
        LAST_RUN["controls"] = controls

        stats = dict(normalized.get("summary_stats") or {})
        stats["date_from"] = date_from or "All"
        stats["date_to"] = date_to or "All"
        stats["filtered_rows"] = len(filtered_df)
        LAST_RUN["stats"] = stats

        LAST_RUN["matched_preview"] = df_to_records(reconciliation.get("matched_df"), 25)
        LAST_RUN["matched_with_exceptions_preview"] = df_to_records(
            reconciliation.get("matched_with_exceptions_df"), 25
        )
        LAST_RUN["unmatched_debits_preview"] = df_to_records(reconciliation.get("unmatched_debits_df"), 25)
        LAST_RUN["unmatched_credits_preview"] = df_to_records(reconciliation.get("unmatched_credits_df"), 25)
        LAST_RUN["exceptions_preview"] = df_to_records(reconciliation.get("exceptions_df"), 25)
        LAST_RUN["transaction_status_preview"] = df_to_records(reconciliation.get("transaction_status_df"), 25)

        flash("AMTH reconciliation completed successfully using the updated proof and reversal logic.", "success")
        return redirect(url_for("index"))

    except Exception as exc:
        LAST_RUN["error_details"] = traceback.format_exc()
        flash(f"Processing failed: {exc}", "danger")
        return redirect(url_for("index"))


@app.route("/download", methods=["GET"])
def download_result():
    output_file = LAST_RUN.get("output_file")

    if not output_file or not Path(output_file).exists():
        flash("No output file is available yet.", "warning")
        return redirect(url_for("index"))

    return send_file(output_file, as_attachment=True)


# ---------------------------------------------------
# HTML TEMPLATE
# ---------------------------------------------------
TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>AMTH Bank Reconciliation Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background: #f5f7fb; }
        .card { border: 0; border-radius: 16px; box-shadow: 0 8px 24px rgba(0,0,0,.06); }
        .table-wrap { overflow-x: auto; }
        .metric { font-size: 1.4rem; font-weight: 700; }
        .small-muted { color: #6c757d; font-size: .9rem; }
        .section-title { font-weight: 700; margin-bottom: 12px; }
        pre.debug-box {
            white-space: pre-wrap;
            word-break: break-word;
            background: #111827;
            color: #f8fafc;
            padding: 12px;
            border-radius: 12px;
            font-size: .85rem;
        }
    </style>
</head>
<body>
<div class="container py-4">
    <div class="d-flex justify-content-between align-items-center mb-4">
        <div>
            <h2 class="mb-1">AMTH Bank Reconciliation Dashboard</h2>
            <div class="small-muted">Transaction status keeps all transactions. Proof removes matched items and uses unresolved items only.</div>
        </div>
        {% if output_file %}
            <a href="{{ url_for('download_result') }}" class="btn btn-success">Download Full Result Workbook</a>
        {% endif %}
    </div>

    {% if import_errors %}
    <div class="alert alert-danger">
        <strong>Module import issue detected.</strong>
        <ul class="mb-0">
            {% for err in import_errors %}
            <li>{{ err }}</li>
            {% endfor %}
        </ul>
    </div>
    {% endif %}

    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        {% for category, message in messages %}
          <div class="alert alert-{{ category }} alert-dismissible fade show" role="alert">
            {{ message }}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
          </div>
        {% endfor %}
      {% endif %}
    {% endwith %}

    <div class="card mb-4">
        <div class="card-body">
            <div class="section-title">Upload GL File</div>
            <form method="post" action="{{ url_for('process_file') }}" enctype="multipart/form-data" class="row g-3">
                <div class="col-md-4">
                    <label class="form-label">GL Excel File</label>
                    <input type="file" class="form-control" name="gl_file" accept=".xlsx,.xls" required>
                </div>
                <div class="col-md-2">
                    <label class="form-label">Sheet Name</label>
                    <input type="text" class="form-control" name="sheet_name" value="GL STATEMENT - NEW">
                </div>
                <div class="col-md-2">
                    <label class="form-label">Date From</label>
                    <input type="date" class="form-control" name="date_from">
                </div>
                <div class="col-md-2">
                    <label class="form-label">Date To</label>
                    <input type="date" class="form-control" name="date_to">
                </div>
                <div class="col-md-2 d-flex align-items-end">
                    <button type="submit" class="btn btn-primary w-100">Run</button>
                </div>
            </form>
        </div>
    </div>

    {% if summary %}
    <div class="row g-3 mb-4">
        <div class="col-md-2"><div class="card"><div class="card-body"><div class="small-muted">Matched</div><div class="metric">{{ summary.total_matched }}</div></div></div></div>
        <div class="col-md-2"><div class="card"><div class="card-body"><div class="small-muted">Matched With Exceptions</div><div class="metric">{{ summary.total_matched_with_exceptions }}</div></div></div></div>
        <div class="col-md-2"><div class="card"><div class="card-body"><div class="small-muted">Unmatched Debits</div><div class="metric">{{ summary.total_unmatched_debits }}</div></div></div></div>
        <div class="col-md-2"><div class="card"><div class="card-body"><div class="small-muted">Unmatched Credits</div><div class="metric">{{ summary.total_unmatched_credits }}</div></div></div></div>
        <div class="col-md-2"><div class="card"><div class="card-body"><div class="small-muted">Exceptions</div><div class="metric">{{ summary.total_exceptions }}</div></div></div></div>
        <div class="col-md-2"><div class="card"><div class="card-body"><div class="small-muted">Valid Rows</div><div class="metric">{{ summary.total_valid_rows }}</div></div></div></div>
    </div>
    {% endif %}

    <div class="row g-4">
        <div class="col-lg-6">
            <div class="card h-100">
                <div class="card-body">
                    <div class="section-title">Normalization Controls</div>
                    {% if controls %}
                    <div class="table-wrap">
                        <table class="table table-sm">
                            <tbody>
                                {% for key, value in controls.items() %}
                                <tr>
                                    <th class="text-capitalize">{{ key.replace('_', ' ') }}</th>
                                    <td>{{ value }}</td>
                                </tr>
                                {% endfor %}
                            </tbody>
                        </table>
                    </div>
                    {% else %}
                    <div class="small-muted">No control summary yet.</div>
                    {% endif %}
                </div>
            </div>
        </div>

        <div class="col-lg-6">
            <div class="card h-100">
                <div class="card-body">
                    <div class="section-title">Validation Statistics</div>
                    {% if stats %}
                    <div class="table-wrap">
                        <table class="table table-sm">
                            <tbody>
                                {% for key, value in stats.items() %}
                                <tr>
                                    <th class="text-capitalize">{{ key.replace('_', ' ') }}</th>
                                    <td>{{ value }}</td>
                                </tr>
                                {% endfor %}
                            </tbody>
                        </table>
                    </div>
                    {% else %}
                    <div class="small-muted">No validation statistics yet.</div>
                    {% endif %}
                </div>
            </div>
        </div>

        <div class="col-12"><div class="card"><div class="card-body">
            <div class="section-title">Matched</div>
            {{ render_table(matched_preview)|safe }}
        </div></div></div>

        <div class="col-12"><div class="card"><div class="card-body">
            <div class="section-title">Matched With Exceptions</div>
            {{ render_table(matched_with_exceptions_preview)|safe }}
        </div></div></div>

        <div class="col-lg-6"><div class="card"><div class="card-body">
            <div class="section-title">Unmatched Debits</div>
            {{ render_table(unmatched_debits_preview)|safe }}
        </div></div></div>

        <div class="col-lg-6"><div class="card"><div class="card-body">
            <div class="section-title">Unmatched Credits</div>
            {{ render_table(unmatched_credits_preview)|safe }}
        </div></div></div>

        <div class="col-12"><div class="card"><div class="card-body">
            <div class="section-title">Exceptions</div>
            {{ render_table(exceptions_preview)|safe }}
        </div></div></div>

        <div class="col-12"><div class="card"><div class="card-body">
            <div class="section-title">Transaction Status Preview</div>
            {{ render_table(transaction_status_preview)|safe }}
        </div></div></div>

        {% if error_details %}
        <div class="col-12">
            <div class="card border-danger">
                <div class="card-body">
                    <div class="section-title text-danger">Technical Error Details</div>
                    <pre class="debug-box">{{ error_details }}</pre>
                </div>
            </div>
        </div>
        {% endif %}
    </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""


# ---------------------------------------------------
# CONTEXT PROCESSOR
# ---------------------------------------------------
@app.context_processor
def utility_processor():
    def render_table(records: list[dict]) -> str:
        if not records:
            return '<div class="small-muted">No data available.</div>'

        columns = list(records[0].keys())
        html_parts = ['<div class="table-wrap"><table class="table table-bordered table-sm align-middle">']
        html_parts.append('<thead class="table-light"><tr>')

        for col in columns:
            html_parts.append(f'<th>{html.escape(str(col))}</th>')

        html_parts.append('</tr></thead><tbody>')

        for row in records:
            html_parts.append('<tr>')
            for col in columns:
                value = row.get(col, "")
                html_parts.append(f'<td>{html.escape(str(value))}</td>')
            html_parts.append('</tr>')

        html_parts.append('</tbody></table></div>')
        return ''.join(html_parts)

    return dict(render_table=render_table)


# ---------------------------------------------------
# APP START
# ---------------------------------------------------
if __name__ == "__main__":
    print("Starting Flask app...")
    app.run(debug=True, use_reloader=False)