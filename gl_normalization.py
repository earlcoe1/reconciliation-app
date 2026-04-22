from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "Transaction Date",
    "Description",
    "Inst Code",
    "Value Date",
    "Posting Date",
    "Type",
    "Trn Ref No",
    "External Reference Number",
    "Module",
    "User Id",
    "Authoriser",
    "Withdrawals",
    "Deposits",
    "Balance",
]

RENAMED_COLUMNS = {
    "Transaction Date": "transaction_date",
    "Description": "description_raw",
    "Inst Code": "inst_code",
    "Value Date": "value_date",
    "Posting Date": "posting_date",
    "Type": "type_raw",
    "Trn Ref No": "trn_ref_no",
    "External Reference Number": "external_ref_no",
    "Module": "module",
    "User Id": "user_id",
    "Authoriser": "authoriser",
    "Withdrawals": "withdrawals",
    "Deposits": "deposits",
    "Balance": "balance",
}


@dataclass
class ControlSummary:
    currency: Optional[str]
    opening_balance: float
    closing_balance_header: float
    account_number: Optional[str]
    total_withdrawals_header: float
    total_deposits_header: float
    statement_period: Optional[str]
    total_rows_read: int
    total_rows_cleaned: int
    total_valid_rows: int
    total_exception_rows: int
    total_withdrawals_calc: float
    total_deposits_calc: float
    closing_balance_computed: float
    closing_balance_match: bool
    withdrawals_match: bool
    deposits_match: bool


def clean_text(value: Any) -> Optional[str]:
    if pd.isna(value):
        return None
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text if text else None


def normalize_inst_code(value: Any) -> Optional[str]:
    if pd.isna(value):
        return None
    text = str(value).strip().upper()
    text = re.sub(r"\s+", "", text)
    return text if text else None


def extract_rrn_from_description(description: Any) -> Optional[str]:
    """Extract only the numeric value that appears after `RRN:` in the description."""
    text = clean_text(description)
    if not text:
        return None

    match = re.search(r"RRN\s*:\s*(\d+)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def derive_match_key(inst_code: Any, description: Any) -> Tuple[Optional[str], str]:
    """Use INST code by default, but fall back to RRN when required."""
    normalized_inst = normalize_inst_code(inst_code)
    rrn = extract_rrn_from_description(description)

    if normalized_inst == "604000000000" and rrn:
        return rrn, "RRN_FROM_DESCRIPTION_FOR_604000000000"

    if not normalized_inst and rrn:
        return rrn, "RRN_FROM_DESCRIPTION_FOR_MISSING_INST_CODE"

    if normalized_inst:
        return normalized_inst, "INST_CODE"

    return None, "MISSING_INST_CODE_AND_RRN"


def safe_to_numeric(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        if isinstance(value, str):
            value = value.replace(",", "").strip()
            if not value:
                return default
        return float(value)
    except (ValueError, TypeError):
        return default


def to_datetime_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def first_non_null(values: List[Any], default: Any = None) -> Any:
    for value in values:
        if pd.notna(value):
            text = str(value).strip()
            if text:
                return value
    return default


def find_row_by_label(summary_df: pd.DataFrame, label_keywords: List[str]) -> Optional[int]:
    lower_keywords = [k.lower() for k in label_keywords]
    for i in range(len(summary_df)):
        row_values = [clean_text(v) for v in summary_df.iloc[i].tolist()]
        row_text = " | ".join([v.lower() for v in row_values if v])
        if all(keyword in row_text for keyword in lower_keywords):
            return i
    return None


def extract_row_value(summary_df: pd.DataFrame, row_index: Optional[int]) -> Any:
    if row_index is None:
        return None
    row = summary_df.iloc[row_index].tolist()
    for value in reversed(row):
        if pd.notna(value):
            text = str(value).strip()
            if text:
                return value
    return None


def ensure_expected_columns(df: pd.DataFrame, expected_columns: List[str]) -> None:
    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError("Missing expected columns in transaction table: " + ", ".join(missing))


def extract_summary_section(
    file_path: str | Path,
    sheet_name: str,
    nrows: int = 9
) -> Dict[str, Any]:
    summary_df = pd.read_excel(file_path, sheet_name=sheet_name, header=None, nrows=nrows)

    fixed_currency = summary_df.iloc[1, 6] if summary_df.shape[0] > 1 and summary_df.shape[1] > 6 else None
    fixed_opening_balance = summary_df.iloc[2, 6] if summary_df.shape[0] > 2 and summary_df.shape[1] > 6 else None
    fixed_closing_balance = summary_df.iloc[3, 6] if summary_df.shape[0] > 3 and summary_df.shape[1] > 6 else None
    fixed_account_number = summary_df.iloc[4, 6] if summary_df.shape[0] > 4 and summary_df.shape[1] > 6 else None
    fixed_total_withdrawals = summary_df.iloc[5, 6] if summary_df.shape[0] > 5 and summary_df.shape[1] > 6 else None
    fixed_total_deposits = summary_df.iloc[6, 6] if summary_df.shape[0] > 6 and summary_df.shape[1] > 6 else None
    fixed_statement_period = summary_df.iloc[7, 6] if summary_df.shape[0] > 7 and summary_df.shape[1] > 6 else None

    currency_row = find_row_by_label(summary_df, ["currency"])
    opening_row = find_row_by_label(summary_df, ["opening", "balance"])
    closing_row = find_row_by_label(summary_df, ["closing", "balance"])
    account_row = find_row_by_label(summary_df, ["account"])
    withdrawals_row = find_row_by_label(summary_df, ["withdraw"])
    deposits_row = find_row_by_label(summary_df, ["deposit"])
    period_row = find_row_by_label(summary_df, ["statement"])

    return {
        "currency": clean_text(first_non_null([fixed_currency, extract_row_value(summary_df, currency_row)])),
        "opening_balance": safe_to_numeric(first_non_null([fixed_opening_balance, extract_row_value(summary_df, opening_row)])),
        "closing_balance": safe_to_numeric(first_non_null([fixed_closing_balance, extract_row_value(summary_df, closing_row)])),
        "account_number": clean_text(first_non_null([fixed_account_number, extract_row_value(summary_df, account_row)])),
        "total_withdrawals_header": safe_to_numeric(first_non_null([fixed_total_withdrawals, extract_row_value(summary_df, withdrawals_row)])),
        "total_deposits_header": safe_to_numeric(first_non_null([fixed_total_deposits, extract_row_value(summary_df, deposits_row)])),
        "statement_period": clean_text(first_non_null([fixed_statementPeriod if 'fixed_statementPeriod' in locals() else fixed_statement_period, extract_row_value(summary_df, period_row)])),
    }


def read_transaction_table(
    file_path: str | Path,
    sheet_name: str,
    header_row: int = 9
) -> pd.DataFrame:
    df = pd.read_excel(file_path, sheet_name=sheet_name, header=header_row)
    df = df.loc[:, ~df.columns.astype(str).str.contains(r"^Unnamed", na=False)]
    ensure_expected_columns(df, EXPECTED_COLUMNS)
    return df[EXPECTED_COLUMNS].copy()


def derive_entry_side(type_raw: Any, withdrawals: float, deposits: float) -> str:
    type_clean = normalize_inst_code(type_raw)

    if type_clean == "DR":
        return "DEBIT"
    if type_clean == "CR":
        return "CREDIT"

    if withdrawals > 0 and deposits == 0:
        return "DEBIT"
    if deposits > 0 and withdrawals == 0:
        return "CREDIT"

    if withdrawals < 0 and deposits == 0:
        return "DEBIT"
    if deposits < 0 and withdrawals == 0:
        return "CREDIT"

    return "INVALID"


def normalize_transactions(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df = df.rename(columns=RENAMED_COLUMNS)
    df["row_id"] = np.arange(1, len(df) + 1)

    text_columns = [
        "description_raw", "inst_code", "type_raw", "trn_ref_no",
        "external_ref_no", "module", "user_id", "authoriser",
    ]
    for col in text_columns:
        df[col] = df[col].apply(clean_text)

    df["inst_code"] = df["inst_code"].apply(normalize_inst_code)
    df["description_clean"] = df["description_raw"].apply(clean_text)
    df["rrn_extracted"] = df["description_clean"].apply(extract_rrn_from_description)

    for col in ["transaction_date", "value_date", "posting_date"]:
        df[col] = to_datetime_series(df[col])

    for col in ["withdrawals", "deposits", "balance"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["withdrawals"] = df["withdrawals"].fillna(0.0)
    df["deposits"] = df["deposits"].fillna(0.0)

    df["entry_side"] = df.apply(
        lambda row: derive_entry_side(
            row["type_raw"],
            safe_to_numeric(row["withdrawals"]),
            safe_to_numeric(row["deposits"]),
        ),
        axis=1,
    )

    # Specific reconciliation key:
    # 1) Use INST code by default
    # 2) If INST code is 604000000000, use the digits after RRN: from description
    # 3) If INST code is missing, use the digits after RRN: from description
    match_key_data = df.apply(
        lambda row: derive_match_key(row["inst_code"], row["description_clean"]),
        axis=1,
        result_type="expand",
    )
    match_key_data.columns = ["match_key", "match_key_source"]
    df[["match_key", "match_key_source"]] = match_key_data

    # Base amount preserving raw sign
    def get_raw_amount(row):
        if row["entry_side"] == "DEBIT":
            return safe_to_numeric(row["withdrawals"])
        if row["entry_side"] == "CREDIT":
            return safe_to_numeric(row["deposits"])
        return 0.0

    df["raw_amount"] = df.apply(get_raw_amount, axis=1)
    df["amount"] = df["raw_amount"].abs()

    # Signed amount used for reconciliation
    # CREDIT positive if raw credit positive, negative if raw credit negative
    # DEBIT negative if raw debit positive, positive if raw debit negative
    def get_signed_amount(row):
        raw_amt = safe_to_numeric(row["raw_amount"])
        if row["entry_side"] == "CREDIT":
            return raw_amt
        if row["entry_side"] == "DEBIT":
            return -raw_amt
        return 0.0

    df["signed_amount"] = df.apply(get_signed_amount, axis=1)

    blank_mask = (
        df["transaction_date"].isna()
        & df["inst_code"].isna()
        & df["description_raw"].isna()
        & (df["withdrawals"].fillna(0) == 0)
        & (df["deposits"].fillna(0) == 0)
        & df["balance"].isna()
    )
    df = df.loc[~blank_mask].copy()
    df["row_id"] = np.arange(1, len(df) + 1)

    return df


def build_duplicate_inst_code_set(df: pd.DataFrame) -> set[str]:
    key_series = df["match_key"].dropna()
    duplicates = key_series[key_series.duplicated(keep=False)]
    return set(duplicates.tolist())


def validate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    validated = df.copy()
    duplicate_keys = build_duplicate_inst_code_set(validated)

    statuses = []
    notes_list = []

    for _, row in validated.iterrows():
        row_notes = []
        status = "VALID"

        match_key = row.get("match_key")
        withdrawals = safe_to_numeric(row.get("withdrawals"), default=0.0)
        deposits = safe_to_numeric(row.get("deposits"), default=0.0)
        transaction_date = row.get("transaction_date")
        value_date = row.get("value_date")
        balance = row.get("balance")
        entry_side = row.get("entry_side")

        if not match_key:
            row_notes.append("Missing INST Code and no RRN found in Description")
            status = "ERROR"
        elif row.get("match_key_source") == "RRN_FROM_DESCRIPTION_FOR_MISSING_INST_CODE":
            row_notes.append("INST Code missing - used RRN from Description")
            if status == "VALID":
                status = "VALID_WITH_WARNING"
        elif row.get("match_key_source") == "RRN_FROM_DESCRIPTION_FOR_604000000000":
            row_notes.append("INST Code 604000000000 replaced with RRN from Description")
            if status == "VALID":
                status = "VALID_WITH_WARNING"

        if match_key and match_key in duplicate_keys:
            row_notes.append("Duplicate INST Code")
            if status == "VALID":
                status = "VALID_WITH_WARNING"

        if withdrawals == 0 and deposits == 0:
            row_notes.append("No transaction amount populated")
            status = "ERROR"

        if pd.isna(transaction_date):
            row_notes.append("Missing Transaction Date")
            status = "ERROR"

        if pd.isna(value_date):
            row_notes.append("Missing Value Date")
            if status == "VALID":
                status = "VALID_WITH_WARNING"

        if pd.isna(balance):
            row_notes.append("Missing Balance")
            if status == "VALID":
                status = "VALID_WITH_WARNING"

        if entry_side == "INVALID":
            row_notes.append("Invalid debit/credit classification")
            status = "ERROR"

        if not row_notes:
            row_notes.append("OK")

        statuses.append(status)
        notes_list.append("; ".join(row_notes))

    validated["validation_status"] = statuses
    validated["validation_notes"] = notes_list
    return validated


def compute_controls(df: pd.DataFrame, summary: Dict[str, Any]) -> Dict[str, Any]:
    total_withdrawals_calc = float(df["withdrawals"].fillna(0).sum())
    total_deposits_calc = float(df["deposits"].fillna(0).sum())

    opening_balance = safe_to_numeric(summary.get("opening_balance"), 0.0)
    closing_balance_header = safe_to_numeric(summary.get("closing_balance"), 0.0)
    total_withdrawals_header = safe_to_numeric(summary.get("total_withdrawals_header"), 0.0)
    total_deposits_header = safe_to_numeric(summary.get("total_deposits_header"), 0.0)

    closing_balance_computed = opening_balance + total_deposits_calc - total_withdrawals_calc

    return {
        "currency": summary.get("currency"),
        "opening_balance": opening_balance,
        "closing_balance_header": closing_balance_header,
        "account_number": summary.get("account_number"),
        "total_withdrawals_header": total_withdrawals_header,
        "total_deposits_header": total_deposits_header,
        "statement_period": summary.get("statement_period"),
        "total_withdrawals_calc": total_withdrawals_calc,
        "total_deposits_calc": total_deposits_calc,
        "closing_balance_computed": closing_balance_computed,
        "closing_balance_match": round(closing_balance_computed, 2) == round(closing_balance_header, 2),
        "withdrawals_match": round(total_withdrawals_calc, 2) == round(total_withdrawals_header, 2),
        "deposits_match": round(total_deposits_calc, 2) == round(total_deposits_header, 2),
    }


def split_result_sets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    valid_df = df[df["validation_status"].isin(["VALID", "VALID_WITH_WARNING"])].copy()
    exception_df = df[df["validation_status"] == "ERROR"].copy()
    return valid_df, exception_df


def build_summary_stats(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "total_rows": int(len(df)),
        "valid_rows": int((df["validation_status"] == "VALID").sum()),
        "valid_with_warning_rows": int((df["validation_status"] == "VALID_WITH_WARNING").sum()),
        "error_rows": int((df["validation_status"] == "ERROR").sum()),
        "missing_inst_code_rows": int(df["validation_notes"].fillna("").str.contains("Missing INST Code", regex=False).sum()),
        "duplicate_inst_code_rows": int(df["validation_notes"].fillna("").str.contains("Duplicate INST Code").sum()),
        "missing_transaction_date_rows": int(df["validation_notes"].fillna("").str.contains("Missing Transaction Date").sum()),
        "missing_value_date_rows": int(df["validation_notes"].fillna("").str.contains("Missing Value Date").sum()),
    }


def control_summary_dataclass(
    controls: Dict[str, Any],
    total_rows_read: int,
    total_rows_cleaned: int,
    total_valid_rows: int,
    total_exception_rows: int,
) -> ControlSummary:
    return ControlSummary(
        currency=controls.get("currency"),
        opening_balance=float(controls.get("opening_balance", 0.0)),
        closing_balance_header=float(controls.get("closing_balance_header", 0.0)),
        account_number=controls.get("account_number"),
        total_withdrawals_header=float(controls.get("total_withdrawals_header", 0.0)),
        total_deposits_header=float(controls.get("total_deposits_header", 0.0)),
        statement_period=controls.get("statement_period"),
        total_rows_read=total_rows_read,
        total_rows_cleaned=total_rows_cleaned,
        total_valid_rows=total_valid_rows,
        total_exception_rows=total_exception_rows,
        total_withdrawals_calc=float(controls.get("total_withdrawals_calc", 0.0)),
        total_deposits_calc=float(controls.get("total_deposits_calc", 0.0)),
        closing_balance_computed=float(controls.get("closing_balance_computed", 0.0)),
        closing_balance_match=bool(controls.get("closing_balance_match", False)),
        withdrawals_match=bool(controls.get("withdrawals_match", False)),
        deposits_match=bool(controls.get("deposits_match", False)),
    )


def export_results_to_excel(
    output_path: str | Path,
    cleaned_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    exception_df: pd.DataFrame,
    controls: Dict[str, Any],
    summary_stats: Dict[str, Any],
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        cleaned_df.to_excel(writer, sheet_name="cleaned_transactions", index=False)
        valid_df.to_excel(writer, sheet_name="valid_transactions", index=False)
        exception_df.to_excel(writer, sheet_name="exceptions", index=False)
        pd.DataFrame([controls]).to_excel(writer, sheet_name="controls", index=False)
        pd.DataFrame([summary_stats]).to_excel(writer, sheet_name="summary_stats", index=False)


def process_gl_file(
    file_path: str | Path,
    sheet_name: str = "GL STATEMENT - NEW",
    export_excel: bool = False,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    summary = extract_summary_section(file_path=file_path, sheet_name=sheet_name)
    raw_df = read_transaction_table(file_path=file_path, sheet_name=sheet_name)
    total_rows_read = len(raw_df)

    cleaned_df = normalize_transactions(raw_df)
    total_rows_cleaned = len(cleaned_df)

    cleaned_df = validate_transactions(cleaned_df)
    valid_df, exception_df = split_result_sets(cleaned_df)

    controls = compute_controls(cleaned_df, summary)
    summary_stats = build_summary_stats(cleaned_df)

    control_summary = control_summary_dataclass(
        controls=controls,
        total_rows_read=total_rows_read,
        total_rows_cleaned=total_rows_cleaned,
        total_valid_rows=len(valid_df),
        total_exception_rows=len(exception_df),
    )

    result = {
        "summary": summary,
        "control_summary": asdict(control_summary),
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "valid_df": valid_df,
        "exception_df": exception_df,
        "controls": controls,
        "summary_stats": summary_stats,
    }

    if export_excel:
        if output_path is None:
            output_path = file_path.with_name(f"{file_path.stem}_normalized_output.xlsx")

        export_results_to_excel(
            output_path=output_path,
            cleaned_df=cleaned_df,
            valid_df=valid_df,
            exception_df=exception_df,
            controls=asdict(control_summary),
            summary_stats=summary_stats,
        )
        result["output_path"] = str(output_path)

    return result