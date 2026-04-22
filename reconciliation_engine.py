from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd


# =========================================================
# CONFIG
# =========================================================
TOLERANCE = 0.005

PROOF_RECON_NO = "USD238400157"
PROOF_CATEGORY = "CARD_SUSPENSE_PAYABLE"
PROOF_CURRENCY = "USD"
PROOF_BRANCH_CODE = "914"
PROOF_CLUSTER = "Liberia"


# =========================================================
# HELPERS
# =========================================================
def parse_amount(value) -> float:
    if pd.isna(value):
        return 0.0

    s = str(value).strip()
    if not s:
        return 0.0

    s = s.replace(",", "").replace(" ", "")

    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]

    s = re.sub(r"[^0-9.\-]", "", s)

    try:
        return float(s)
    except Exception:
        return 0.0


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value)
    s = s.replace("_x000D_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_rrn(description: str, external_ref: str = "", trn_ref_no: str = "", inst_code: str = "") -> str:
    text = " ".join(
        [
            normalize_text(description),
            normalize_text(external_ref),
            normalize_text(trn_ref_no),
            normalize_text(inst_code),
        ]
    )

    patterns = [
        r"RRN[:\s]*([0-9]{6,18})",
        r"\b([0-9]{12})\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1)

    return ""


def clean_key(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    s = re.sub(r"\s+", "", s)
    return s


def canonical_desc_for_dedupe(text: str) -> str:
    s = normalize_text(text).upper()
    s = re.sub(r"\b[0-9]{12,19}\b", "", s)
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def excel_or_datetime_to_timestamp(value):
    if pd.isna(value):
        return pd.NaT

    if isinstance(value, pd.Timestamp):
        return value

    try:
        f = float(value)
        if f > 20000:
            return pd.Timestamp("1899-12-30") + pd.to_timedelta(f, unit="D")
    except Exception:
        pass

    try:
        return pd.to_datetime(value, errors="coerce")
    except Exception:
        return pd.NaT


def money(value: float) -> float:
    return round(float(value or 0.0), 2)


# =========================================================
# DATA PREP
# =========================================================
def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    expected_cols = [
        "transaction_date",
        "description_raw",
        "inst_code",
        "value_date",
        "posting_date",
        "type_raw",
        "trn_ref_no",
        "external_ref_no",
        "module",
        "user_id",
        "authoriser",
        "withdrawals",
        "deposits",
        "balance",
    ]

    for col in expected_cols:
        if col not in data.columns:
            data[col] = None

    data["description_raw"] = data["description_raw"].apply(normalize_text)
    data["description_clean"] = data["description_raw"]

    data["inst_code"] = data["inst_code"].apply(clean_key)
    data["trn_ref_no"] = data["trn_ref_no"].apply(clean_key)
    data["external_ref_no"] = data["external_ref_no"].apply(clean_key)

    data["withdrawals"] = data["withdrawals"].apply(parse_amount)
    data["deposits"] = data["deposits"].apply(parse_amount)
    data["balance"] = data["balance"].apply(parse_amount)

    data["transaction_date"] = data["transaction_date"].apply(excel_or_datetime_to_timestamp)
    data["posting_date"] = data["posting_date"].apply(excel_or_datetime_to_timestamp)
    data["value_date"] = data["value_date"].apply(excel_or_datetime_to_timestamp)

    data["rrn_extracted"] = data.apply(
        lambda r: extract_rrn(
            description=r.get("description_raw", ""),
            external_ref=r.get("external_ref_no", ""),
            trn_ref_no=r.get("trn_ref_no", ""),
            inst_code=r.get("inst_code", ""),
        ),
        axis=1,
    )

    data["signed_amount"] = data["deposits"] - data["withdrawals"]
    data["amount"] = data["signed_amount"].abs()

    data["debit_equivalent"] = data["signed_amount"].apply(lambda x: abs(x) if x < 0 else 0.0)
    data["credit_equivalent"] = data["signed_amount"].apply(lambda x: x if x > 0 else 0.0)

    def resolve_entry_side(x: float) -> str:
        if x > 0:
            return "CREDIT"
        if x < 0:
            return "DEBIT"
        return "ZERO"

    data["entry_side"] = data["signed_amount"].apply(resolve_entry_side)

    def resolve_match_key(row) -> tuple[str, str]:
        inst = clean_key(row.get("inst_code", ""))
        rrn = clean_key(row.get("rrn_extracted", ""))

        if inst and inst not in {"0", "000000000000"}:
            return inst, "INST_CODE"
        if rrn:
            return rrn, "RRN_EXTRACTED"
        if inst:
            return inst, "INST_CODE_FALLBACK"
        return "", "NO_KEY"

    resolved = data.apply(resolve_match_key, axis=1)
    data["match_key"] = resolved.apply(lambda x: x[0])
    data["match_key_source"] = resolved.apply(lambda x: x[1])

    data["validation_status"] = "VALID"
    data["validation_notes"] = ""

    invalid_mask = (data["amount"].abs() < TOLERANCE) | (data["entry_side"] == "ZERO")
    data.loc[invalid_mask, "validation_status"] = "INVALID"
    data.loc[invalid_mask, "validation_notes"] = "Zero amount or unresolved signed amount"

    missing_key_mask = data["match_key"].eq("")
    data.loc[missing_key_mask & ~invalid_mask, "validation_status"] = "VALID_WITH_WARNING"
    data.loc[missing_key_mask & ~invalid_mask, "validation_notes"] = "Missing match key"

    data = data.reset_index(drop=True)
    data["row_id"] = data.index + 1

    return data


def deduplicate_same_side_mirrors(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = data.copy()

    df["posting_date_key"] = df["posting_date"].dt.strftime("%Y-%m-%d").fillna("")
    df["txn_date_key"] = df["transaction_date"].dt.strftime("%Y-%m-%d").fillna("")
    df["canonical_desc"] = df["description_clean"].apply(canonical_desc_for_dedupe)

    df["dedupe_key"] = (
        df["entry_side"].astype(str) + "|"
        + df["amount"].round(2).astype(str) + "|"
        + df["match_key"].astype(str) + "|"
        + df["posting_date_key"].astype(str) + "|"
        + df["txn_date_key"].astype(str) + "|"
        + df["canonical_desc"].astype(str)
    )

    duplicate_mask = df.duplicated(subset=["dedupe_key"], keep="first")

    duplicates_removed = df.loc[duplicate_mask].copy()
    deduped = df.loc[~duplicate_mask].copy()

    deduped = deduped.drop(columns=["posting_date_key", "txn_date_key", "canonical_desc", "dedupe_key"], errors="ignore")
    duplicates_removed = duplicates_removed.drop(columns=["posting_date_key", "txn_date_key", "canonical_desc"], errors="ignore")

    return deduped, duplicates_removed


# =========================================================
# CLASSIFICATION
# =========================================================
def summarize_group(group: pd.DataFrame) -> dict:
    debit_rows = group[group["signed_amount"] < 0]
    credit_rows = group[group["signed_amount"] > 0]

    total_debit = money(debit_rows["debit_equivalent"].sum())
    total_credit = money(credit_rows["credit_equivalent"].sum())
    difference = money(abs(total_debit - total_credit))
    signed_total = money(group["signed_amount"].sum())

    if difference < TOLERANCE:
        status = "MATCHED"
        reason = "Debit and credit net to zero after sign normalization"
        match_basis = "ZERO_NET"
    elif total_debit > 0 and total_credit > 0:
        status = "MATCHED_WITH_EXCEPTION"
        reason = "Same match key has debit and credit activity, but normalized signed total does not net to zero"
        match_basis = "SAME_MATCH_KEY_BOTH_SIDES_BUT_NOT_ZERO"
    elif total_debit > 0:
        status = "UNMATCHED_DEBIT"
        reason = "No corresponding credit found for this match key"
        match_basis = "ONLY_DEBITS_FOUND"
    elif total_credit > 0:
        status = "UNMATCHED_CREDIT"
        reason = "No corresponding debit found for this match key"
        match_basis = "ONLY_CREDITS_FOUND"
    else:
        status = "EXCEPTION"
        reason = "Group could not be classified"
        match_basis = "UNCLASSIFIED"

    description_sample = " | ".join(group["description_clean"].fillna("").astype(str).head(3).tolist())

    dates = pd.concat([group["transaction_date"], group["posting_date"]]).dropna()
    min_date_value = dates.min() if not dates.empty else pd.NaT
    max_date_value = dates.max() if not dates.empty else pd.NaT

    return {
        "match_key": clean_key(group["match_key"].iloc[0]),
        "inst_code": clean_key(group["inst_code"].iloc[0] or group["match_key"].iloc[0]),
        "row_ids": ",".join(group["row_id"].astype(str).tolist()),
        "debit_row_ids": ",".join(debit_rows["row_id"].astype(str).tolist()),
        "credit_row_ids": ",".join(credit_rows["row_id"].astype(str).tolist()),
        "debit_count": int(len(debit_rows)),
        "credit_count": int(len(credit_rows)),
        "total_debit": total_debit,
        "total_credit": total_credit,
        "difference": difference,
        "signed_total": signed_total,
        "min_date": min_date_value,
        "max_date": max_date_value,
        "description_sample": description_sample,
        "status": status,
        "match_basis": match_basis,
        "exception_reason": reason,
    }


def classify_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_rows = df[df["validation_status"].isin(["VALID", "VALID_WITH_WARNING"])].copy()
    invalid_rows = df[~df["validation_status"].isin(["VALID", "VALID_WITH_WARNING"])].copy()

    grouped_records = []

    keyed = valid_rows[valid_rows["match_key"].ne("")].copy()
    for _, group in keyed.groupby("match_key", dropna=False):
        grouped_records.append(summarize_group(group))

    unkeyed_valid = valid_rows[valid_rows["match_key"].eq("")].copy()
    if not unkeyed_valid.empty:
        for _, row in unkeyed_valid.iterrows():
            grouped_records.append(
                {
                    "match_key": "",
                    "inst_code": clean_key(row.get("inst_code", "")),
                    "row_ids": str(row["row_id"]),
                    "debit_row_ids": str(row["row_id"]) if row["signed_amount"] < 0 else "",
                    "credit_row_ids": str(row["row_id"]) if row["signed_amount"] > 0 else "",
                    "debit_count": 1 if row["signed_amount"] < 0 else 0,
                    "credit_count": 1 if row["signed_amount"] > 0 else 0,
                    "total_debit": money(row["debit_equivalent"]),
                    "total_credit": money(row["credit_equivalent"]),
                    "difference": money(abs(row["signed_amount"])),
                    "signed_total": money(row["signed_amount"]),
                    "min_date": row.get("posting_date"),
                    "max_date": row.get("posting_date"),
                    "description_sample": row.get("description_clean", ""),
                    "status": "EXCEPTION",
                    "match_basis": "NO_MATCH_KEY",
                    "exception_reason": "Missing match key",
                }
            )

    for _, row in invalid_rows.iterrows():
        grouped_records.append(
            {
                "match_key": "",
                "inst_code": clean_key(row.get("inst_code", "")),
                "row_ids": str(row["row_id"]),
                "debit_row_ids": str(row["row_id"]) if row["signed_amount"] < 0 else "",
                "credit_row_ids": str(row["row_id"]) if row["signed_amount"] > 0 else "",
                "debit_count": 1 if row["signed_amount"] < 0 else 0,
                "credit_count": 1 if row["signed_amount"] > 0 else 0,
                "total_debit": money(row["debit_equivalent"]),
                "total_credit": money(row["credit_equivalent"]),
                "difference": money(abs(row["signed_amount"])),
                "signed_total": money(row["signed_amount"]),
                "min_date": row.get("posting_date"),
                "max_date": row.get("posting_date"),
                "description_sample": row.get("description_clean", ""),
                "status": "EXCEPTION",
                "match_basis": "INVALID_ROW",
                "exception_reason": row.get("validation_notes", "Invalid row"),
            }
        )

    grouped_df = pd.DataFrame(grouped_records)

    if grouped_df.empty:
        grouped_df = pd.DataFrame(
            columns=[
                "match_key", "inst_code", "row_ids", "debit_row_ids", "credit_row_ids",
                "debit_count", "credit_count", "total_debit", "total_credit",
                "difference", "signed_total", "min_date", "max_date",
                "description_sample", "status", "match_basis", "exception_reason",
            ]
        )

    row_status_map = {}
    row_reason_map = {}

    for _, grp in grouped_df.iterrows():
        row_ids = [int(x) for x in str(grp["row_ids"]).split(",") if str(x).strip()]
        for rid in row_ids:
            row_status_map[rid] = grp["status"]
            row_reason_map[rid] = grp["exception_reason"]

    transaction_status_df = df.copy()
    transaction_status_df["reconciliation_status"] = transaction_status_df["row_id"].map(row_status_map).fillna("EXCEPTION")
    transaction_status_df["reconciliation_reason"] = transaction_status_df["row_id"].map(row_reason_map).fillna("Unmapped row")

    return grouped_df, transaction_status_df


# =========================================================
# CONTROL + PROOF
# =========================================================
def build_control_reconciliation(grouped_df: pd.DataFrame, valid_df: pd.DataFrame) -> pd.DataFrame:
    total_valid_debits = money(valid_df["debit_equivalent"].sum())
    total_valid_credits = money(valid_df["credit_equivalent"].sum())

    matched = grouped_df[grouped_df["status"] == "MATCHED"]
    mwe = grouped_df[grouped_df["status"] == "MATCHED_WITH_EXCEPTION"]
    ud = grouped_df[grouped_df["status"] == "UNMATCHED_DEBIT"]
    uc = grouped_df[grouped_df["status"] == "UNMATCHED_CREDIT"]
    ex = grouped_df[grouped_df["status"] == "EXCEPTION"]

    matched_debits = money(matched["total_debit"].sum())
    matched_credits = money(matched["total_credit"].sum())

    mwe_debits = money(mwe["total_debit"].sum())
    mwe_credits = money(mwe["total_credit"].sum())

    unmatched_debits = money(ud["total_debit"].sum())
    unmatched_credits = money(uc["total_credit"].sum())

    exception_debits = money(ex["total_debit"].sum())
    exception_credits = money(ex["total_credit"].sum())

    classified_debits = money(matched_debits + mwe_debits + unmatched_debits + exception_debits)
    classified_credits = money(matched_credits + mwe_credits + unmatched_credits + exception_credits)

    rows = [
        ["Debit Control", "Total Valid Debits", total_valid_debits],
        ["Debit Control", "Matched Debits", matched_debits],
        ["Debit Control", "Matched With Exception Debits", mwe_debits],
        ["Debit Control", "Unmatched Debits", unmatched_debits],
        ["Debit Control", "Exception Debits", exception_debits],
        ["Debit Control", "Total Classified Debits", classified_debits],
        ["Debit Control", "Debit Control Difference", money(total_valid_debits - classified_debits)],

        ["Credit Control", "Total Valid Credits", total_valid_credits],
        ["Credit Control", "Matched Credits", matched_credits],
        ["Credit Control", "Matched With Exception Credits", mwe_credits],
        ["Credit Control", "Unmatched Credits", unmatched_credits],
        ["Credit Control", "Exception Credits", exception_credits],
        ["Credit Control", "Total Classified Credits", classified_credits],
        ["Credit Control", "Credit Control Difference", money(total_valid_credits - classified_credits)],
    ]

    return pd.DataFrame(rows, columns=["Section", "Metric", "Amount"])


def build_proof_report(
    transaction_status_df: pd.DataFrame,
    opening_balance: float = 0.0,
    proof_as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    unresolved_statuses = {
        "MATCHED_WITH_EXCEPTION",
        "UNMATCHED_DEBIT",
        "UNMATCHED_CREDIT",
        "EXCEPTION",
    }

    proof_df = transaction_status_df[
        transaction_status_df["reconciliation_status"].isin(unresolved_statuses)
    ].copy()

    if proof_df.empty:
        out = pd.DataFrame(
            columns=[
                "Cluster", "Amount", "Narration", "RRN", "ReconNo",
                "PostDate", "Inputter", "Category", "Currency", "Age", "Branch Code",
            ]
        )
        proof_balance_row = {
            "Cluster": PROOF_CLUSTER,
            "Amount": money(opening_balance),
            "Narration": "PROOF BALANCE",
            "RRN": "",
            "ReconNo": PROOF_RECON_NO,
            "PostDate": "",
            "Inputter": "",
            "Category": PROOF_CATEGORY,
            "Currency": PROOF_CURRENCY,
            "Age": "",
            "Branch Code": PROOF_BRANCH_CODE,
        }
        return pd.concat([out, pd.DataFrame([proof_balance_row])], ignore_index=True)

    as_of = pd.to_datetime(proof_as_of_date, errors="coerce") if proof_as_of_date else pd.NaT

    def resolve_post_date(row):
        for field in ["posting_date", "transaction_date", "value_date"]:
            value = row.get(field)
            if pd.notna(value):
                return value
        return pd.NaT

    proof_df["PostDate"] = proof_df.apply(resolve_post_date, axis=1)
    proof_df["RRN"] = proof_df.apply(
        lambda r: clean_key(r.get("rrn_extracted")) or clean_key(r.get("match_key")) or clean_key(r.get("inst_code")),
        axis=1,
    )

    proof_df["Amount"] = proof_df["signed_amount"].round(2)

    if pd.notna(as_of):
        proof_df["Age"] = proof_df["PostDate"].apply(
            lambda d: (as_of.normalize() - d.normalize()).days if pd.notna(d) else ""
        )
    else:
        proof_df["Age"] = ""

    out = pd.DataFrame(
        {
            "Cluster": PROOF_CLUSTER,
            "Amount": proof_df["Amount"].round(2),
            "Narration": proof_df["description_clean"],
            "RRN": proof_df["RRN"],
            "ReconNo": PROOF_RECON_NO,
            "PostDate": proof_df["PostDate"].dt.strftime("%Y-%m-%d"),
            "Inputter": proof_df["user_id"].fillna(""),
            "Category": PROOF_CATEGORY,
            "Currency": PROOF_CURRENCY,
            "Age": proof_df["Age"],
            "Branch Code": PROOF_BRANCH_CODE,
        }
    )

    proof_total = money(out["Amount"].sum())
    proof_balance = money(opening_balance + proof_total)

    blank_row = {col: "" for col in out.columns}

    proof_balance_row = {
        "Cluster": PROOF_CLUSTER,
        "Amount": proof_balance,
        "Narration": "PROOF BALANCE",
        "RRN": "",
        "ReconNo": PROOF_RECON_NO,
        "PostDate": "",
        "Inputter": "",
        "Category": PROOF_CATEGORY,
        "Currency": PROOF_CURRENCY,
        "Age": "",
        "Branch Code": PROOF_BRANCH_CODE,
    }

    out = pd.concat(
        [
            out,
            pd.DataFrame([blank_row]),
            pd.DataFrame([proof_balance_row]),
        ],
        ignore_index=True,
    )

    return out


# =========================================================
# SUMMARY
# =========================================================
def build_summary(
    original_df: pd.DataFrame,
    prepared_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
    duplicates_removed_df: pd.DataFrame,
) -> dict:
    return {
        "total_input_rows": int(len(original_df)),
        "total_valid_rows": int((prepared_df["validation_status"].isin(["VALID", "VALID_WITH_WARNING"])).sum()),
        "total_invalid_rows": int((prepared_df["validation_status"] == "INVALID").sum()),
        "total_duplicates_removed": int(len(duplicates_removed_df)),
        "total_matched_groups": int((grouped_df["status"] == "MATCHED").sum()),
        "total_matched_with_exception_groups": int((grouped_df["status"] == "MATCHED_WITH_EXCEPTION").sum()),
        "total_unmatched_debit_groups": int((grouped_df["status"] == "UNMATCHED_DEBIT").sum()),
        "total_unmatched_credit_groups": int((grouped_df["status"] == "UNMATCHED_CREDIT").sum()),
        "total_exception_rows": int((grouped_df["status"] == "EXCEPTION").sum()),
        "total_matched": int((grouped_df["status"] == "MATCHED").sum()),
        "total_matched_with_exceptions": int((grouped_df["status"] == "MATCHED_WITH_EXCEPTION").sum()),
        "total_unmatched_debits": int((grouped_df["status"] == "UNMATCHED_DEBIT").sum()),
        "total_unmatched_credits": int((grouped_df["status"] == "UNMATCHED_CREDIT").sum()),
        "total_exceptions": int((grouped_df["status"] == "EXCEPTION").sum()),
    }


# =========================================================
# EXPORT
# =========================================================
def export_results_to_excel(
    output_path: str | Path,
    proof_report_df: pd.DataFrame,
    control_reconciliation_df: pd.DataFrame,
    transaction_status_df: pd.DataFrame,
    matched_df: pd.DataFrame,
    matched_with_exceptions_df: pd.DataFrame,
    unmatched_debits_df: pd.DataFrame,
    unmatched_credits_df: pd.DataFrame,
    exceptions_df: pd.DataFrame,
    summary: dict,
    duplicates_removed_df: pd.DataFrame,
):
    output_path = Path(output_path)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        proof_report_df.to_excel(writer, index=False, sheet_name="proof_report")
        control_reconciliation_df.to_excel(writer, index=False, sheet_name="control_reconciliation")
        transaction_status_df.to_excel(writer, index=False, sheet_name="transaction_status")
        matched_df.to_excel(writer, index=False, sheet_name="matched")
        matched_with_exceptions_df.to_excel(writer, index=False, sheet_name="matched_with_exceptions")
        unmatched_debits_df.to_excel(writer, index=False, sheet_name="unmatched_debits")
        unmatched_credits_df.to_excel(writer, index=False, sheet_name="unmatched_credits")
        exceptions_df.to_excel(writer, index=False, sheet_name="exceptions")
        pd.DataFrame([summary]).to_excel(writer, index=False, sheet_name="summary")
        duplicates_removed_df.to_excel(writer, index=False, sheet_name="duplicates_removed")


# =========================================================
# MAIN ENTRY
# =========================================================
def run_reconciliation(
    df: pd.DataFrame,
    export_excel: bool = False,
    output_path: Optional[str | Path] = None,
    opening_balance: float = 0.0,
    closing_balance: float = 0.0,
    proof_as_of_date: Optional[str] = None,
):
    original_df = df.copy()

    prepared_df = prepare_dataframe(df)
    deduped_df, duplicates_removed_df = deduplicate_same_side_mirrors(prepared_df)
    grouped_df, transaction_status_df = classify_transactions(deduped_df)

    valid_df = deduped_df[deduped_df["validation_status"].isin(["VALID", "VALID_WITH_WARNING"])].copy()

    control_reconciliation_df = build_control_reconciliation(grouped_df, valid_df)
    proof_report_df = build_proof_report(
        transaction_status_df,
        opening_balance=opening_balance,
        proof_as_of_date=proof_as_of_date,
    )

    matched_df = grouped_df[grouped_df["status"] == "MATCHED"].copy()
    matched_with_exceptions_df = grouped_df[grouped_df["status"] == "MATCHED_WITH_EXCEPTION"].copy()
    unmatched_debits_df = grouped_df[grouped_df["status"] == "UNMATCHED_DEBIT"].copy()
    unmatched_credits_df = grouped_df[grouped_df["status"] == "UNMATCHED_CREDIT"].copy()
    exceptions_df = grouped_df[grouped_df["status"] == "EXCEPTION"].copy()

    summary = build_summary(
        original_df=original_df,
        prepared_df=deduped_df,
        grouped_df=grouped_df,
        duplicates_removed_df=duplicates_removed_df,
    )

    proof_transactions_only = proof_report_df[proof_report_df["Narration"] != "PROOF BALANCE"].copy()
    proof_transactions_only = proof_transactions_only[pd.to_numeric(proof_transactions_only["Amount"], errors="coerce").notna()].copy()

    proof_total = money(pd.to_numeric(proof_transactions_only["Amount"], errors="coerce").sum()) if not proof_transactions_only.empty else 0.0
    proof_balance = money(opening_balance + proof_total)
    proof_difference = money(proof_balance - closing_balance)

    summary["proof_total"] = proof_total
    summary["opening_balance"] = money(opening_balance)
    summary["proof_balance"] = proof_balance
    summary["closing_balance"] = money(closing_balance)
    summary["proof_difference"] = proof_difference

    result = {
        "proof_report_df": proof_report_df,
        "control_reconciliation_df": control_reconciliation_df,
        "transaction_status_df": transaction_status_df,
        "matched_df": matched_df,
        "matched_with_exceptions_df": matched_with_exceptions_df,
        "unmatched_debits_df": unmatched_debits_df,
        "unmatched_credits_df": unmatched_credits_df,
        "exceptions_df": exceptions_df,
        "duplicates_removed_df": duplicates_removed_df,
        "summary": summary,
    }

    if export_excel:
        output_path = output_path or "reconciliation_output.xlsx"
        export_results_to_excel(
            output_path=output_path,
            proof_report_df=proof_report_df,
            control_reconciliation_df=control_reconciliation_df,
            transaction_status_df=transaction_status_df,
            matched_df=matched_df,
            matched_with_exceptions_df=matched_with_exceptions_df,
            unmatched_debits_df=unmatched_debits_df,
            unmatched_credits_df=unmatched_credits_df,
            exceptions_df=exceptions_df,
            summary=summary,
            duplicates_removed_df=duplicates_removed_df,
        )
        result["output_path"] = str(output_path)

    return result