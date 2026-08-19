from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from openpyxl import load_workbook


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 01
# FUNDAMENTAL DATA AUDIT & STANDARDIZATION
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()

# scripts/PYTHON CODES/file.py -> project root
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# SOURCE FOLDERS
# ============================================================

FOLDERS = {
    "fundamentals":
        RAW / "fundamentals_history",

    "income_statement":
        RAW / "financial_statements" / "income_statement",

    "balance_sheet":
        RAW / "financial_statements" / "balance_sheet",

    "cash_flow":
        RAW / "financial_statements" / "cash_flow",

    "valuation":
        RAW / "historical_valuation",

    "earnings_surprises":
        RAW / "earnings_surprises",

    "peer_comps":
        RAW / "peer_comps",
}


EXPECTED_COUNTS = {
    "fundamentals": 5,
    "income_statement": 5,
    "balance_sheet": 5,
    "cash_flow": 1,
    "valuation": 4,
    "earnings_surprises": 1,
    "peer_comps": 1,
}


# ============================================================
# COMPANY IDENTIFICATION
# ============================================================

COMPANY_MAP = {
    "glenmark": "Glenmark",
    "gnp": "Glenmark",

    "sunp": "Sun Pharma",
    "sun pharma": "Sun Pharma",

    "cipla": "Cipla",

    "drrd": "Dr Reddy's",
    "dr reddy": "Dr Reddy's",

    "lupin": "Lupin",
    "lpc": "Lupin",
}


MISSING_TOKENS = {
    "",
    "—",
    "-",
    "--",
    "n/a",
    "#n/a",
    "#n/a n/a",
    "na",
    "nan",
    "none",
    "null",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def company_from_name(path: Path) -> str:

    name = path.name.lower()

    for key, company in COMPANY_MAP.items():

        if key in name:
            return company

    return "Unknown"



def clean_scalar(value):

    if value is None:
        return np.nan

    if isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating,
        ),
    ):

        if isinstance(value, float) and math.isnan(value):
            return np.nan

        return float(value)

    text = str(value).strip()

    if text.lower() in MISSING_TOKENS:
        return np.nan

    # Bloomberg sometimes exports percentages as strings.
    if text.endswith("%"):

        try:

            return float(
                text[:-1]
                .replace(",", "")
                .strip()
            )

        except ValueError:

            return text

    try:

        return float(
            text.replace(",", "")
        )

    except ValueError:

        return text



def period_type(label: str) -> str:

    text = str(label).strip().lower()

    if "est" in text:
        return "Estimate"

    if (
        "ltm" in text
        or "last 12m" in text
        or "current" in text
    ):
        return "LTM"

    if re.search(
        r"\bfy\s*\d{4}\b",
        text,
    ):
        return "Actual"

    return "Other"



def fiscal_year(label: str):

    match = re.search(
        r"fy\s*(\d{4})",
        str(label).lower(),
    )

    if match:
        return int(match.group(1))

    return np.nan


# ============================================================
# WORKBOOK INVENTORY
# ============================================================

def workbook_inventory(
    files: Iterable[Path],
    source_type: str,
):

    rows = []

    for file in sorted(files):

        try:

            wb = load_workbook(
                file,
                data_only=True,
                read_only=True,
            )

            for ws in wb.worksheets:

                rows.append(
                    {
                        "SourceType":
                            source_type,

                        "Company":
                            company_from_name(file),

                        "FileName":
                            file.name,

                        "SheetName":
                            ws.title,

                        "Rows":
                            ws.max_row,

                        "Columns":
                            ws.max_column,

                        "ReadStatus":
                            "PASS",

                        "Error":
                            "",
                    }
                )

        except Exception as exc:

            rows.append(
                {
                    "SourceType":
                        source_type,

                    "Company":
                        company_from_name(file),

                    "FileName":
                        file.name,

                    "SheetName":
                        "",

                    "Rows":
                        np.nan,

                    "Columns":
                        np.nan,

                    "ReadStatus":
                        "FAIL",

                    "Error":
                        str(exc),
                }
            )

    return rows


# ============================================================
# FIND BLOOMBERG PERIOD HEADER
# ============================================================

def find_period_header(rows):

    for i, row in enumerate(rows):

        cells = [
            str(x).strip()
            if x is not None
            else ""
            for x in row
        ]

        period_hits = sum(

            bool(
                re.search(
                    r"\bFY\s*\d{4}\b",
                    x,
                    flags=re.I,
                )
            )

            or "current/ltm" in x.lower()

            or "last 12m" in x.lower()

            for x in cells
        )

        if period_hits >= 3:
            return i

    raise ValueError(
        "Could not locate fiscal-period header row."
    )


# ============================================================
# FINANCIAL STATEMENT PARSER
#
# Handles:
# fundamentals
# income statement
# balance sheet
# cash flow
# ============================================================

def parse_statement(
    file: Path,
    source_type: str,
) -> pd.DataFrame:

    wb = load_workbook(
        file,
        data_only=True,
        read_only=True,
    )

    ws = wb[wb.sheetnames[0]]

    rows = list(
        ws.iter_rows(
            values_only=True
        )
    )

    header_i = find_period_header(rows)

    header = rows[header_i]

    date_row = (
        rows[header_i + 1]
        if header_i + 1 < len(rows)
        else tuple()
    )

    unit_text = (
        str(header[0]).strip()
        if header
        and header[0] is not None
        else ""
    )

    company = company_from_name(file)

    period_cols = []

    for c in range(
        2,
        len(header),
    ):

        label = header[c]

        if label is None:
            continue

        label_text = str(label).strip()

        valid_period = (

            bool(
                re.search(
                    r"\bFY\s*\d{4}\b",
                    label_text,
                    flags=re.I,
                )
            )

            or "current" in label_text.lower()

            or "ltm" in label_text.lower()

            or "last 12m" in label_text.lower()
        )

        if valid_period:

            ending = (
                date_row[c]
                if c < len(date_row)
                else None
            )

            period_cols.append(
                (
                    c,
                    label_text,
                    ending,
                )
            )

    if not period_cols:

        raise ValueError(
            f"No fiscal periods detected in {file.name}"
        )

    output = []

    for row in rows[
        header_i + 2:
    ]:

        metric = (
            row[0]
            if len(row) > 0
            else None
        )

        mnemonic = (
            row[1]
            if len(row) > 1
            else None
        )

        if metric is None:
            continue

        metric_text = str(metric).strip()

        if not metric_text:
            continue

        raw_values = [

            row[c]
            if c < len(row)
            else None

            for c, _, _ in period_cols
        ]

        # Skip pure Bloomberg section headers.
        if (
            all(
                value is None
                for value in raw_values
            )
            and not mnemonic
        ):
            continue

        for (
            column,
            period_label,
            period_end,
        ) in period_cols:

            raw = (
                row[column]
                if column < len(row)
                else None
            )

            value = clean_scalar(raw)

            output.append(
                {
                    "Company":
                        company,

                    "SourceType":
                        source_type,

                    "SourceFile":
                        file.name,

                    "Metric":
                        metric_text,

                    "FieldMnemonic":
                        (
                            str(mnemonic).strip()
                            if mnemonic is not None
                            else ""
                        ),

                    "PeriodLabel":
                        period_label,

                    "PeriodType":
                        period_type(
                            period_label
                        ),

                    "FiscalYear":
                        fiscal_year(
                            period_label
                        ),

                    "PeriodEnd":
                        pd.to_datetime(
                            period_end,
                            errors="coerce",
                        ),

                    "UnitContext":
                        unit_text,

                    "Value":
                        value,
                }
            )

    return pd.DataFrame(output)


# ============================================================
# HISTORICAL VALUATION PARSER
#
# Dynamically handles:
# PE
# EV / Sales
# EV / EBITDA
# P / B
# ============================================================

def parse_valuation(
    file: Path,
) -> pd.DataFrame:

    wb = load_workbook(
        file,
        data_only=True,
        read_only=True,
    )

    ws = wb[wb.sheetnames[0]]

    rows = list(
        ws.iter_rows(
            values_only=True
        )
    )

    header_i = None

    for i, row in enumerate(rows):

        labels = [

            str(x).strip()
            if x is not None
            else ""

            for x in row
        ]

        if (
            labels
            and labels[0].lower() == "date"
            and "PX_LAST" in labels
        ):

            header_i = i
            break

    if header_i is None:

        raise ValueError(
            f"Date/PX_LAST header not found in {file.name}"
        )

    headers = [

        str(x).strip()
        if x is not None
        else ""

        for x in rows[header_i]
    ]

    px_col = headers.index(
        "PX_LAST"
    )

    metric_cols = [

        i

        for i, header in enumerate(headers)

        if (
            i > 0
            and header
            and header != "PX_LAST"
        )
    ]

    company = company_from_name(file)

    output = []

    for row in rows[
        header_i + 1:
    ]:

        raw_date = (
            row[0]
            if len(row)
            else None
        )

        date = pd.to_datetime(
            raw_date,
            errors="coerce",
        )

        # Bloomberg first output row can contain a formula
        # instead of a cached date. Ignore it.
        if pd.isna(date):
            continue

        price = clean_scalar(
            row[px_col]
            if px_col < len(row)
            else None
        )

        for column in metric_cols:

            value = clean_scalar(

                row[column]

                if column < len(row)

                else None
            )

            output.append(
                {
                    "Company":
                        company,

                    "Date":
                        date,

                    "Price":
                        price,

                    "ValuationMetric":
                        headers[column],

                    "Value":
                        value,

                    "SourceFile":
                        file.name,
                }
            )

    return pd.DataFrame(output)


# ============================================================
# EARNINGS SURPRISE PARSER
# ============================================================

def parse_earnings_surprises(
    file: Path,
) -> pd.DataFrame:

    df = pd.read_excel(
        file,
        sheet_name=0,
        engine="openpyxl",
    )

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    df = (
        df
        .dropna(how="all")
        .copy()
    )

    if "Ann Date" not in df.columns:

        raise ValueError(
            f"'Ann Date' not found in {file.name}"
        )

    # Bloomberg uses MM/DD/YYYY here.
    df["Ann Date"] = pd.to_datetime(
        df["Ann Date"],
        format="mixed",
        errors="coerce",
    )

    df = df[
        df["Ann Date"].notna()
    ].copy()

    for column in [
        "Reported",
        "Comp",
        "Estimate",
    ]:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    for column in [
        "%Surp",
        "%Guid Surp",
    ]:

        if column not in df.columns:
            continue

        cleaned = (
            df[column]
            .astype("string")
            .str.replace(
                "%",
                "",
                regex=False,
            )
        )

        df[column] = pd.to_numeric(
            cleaned,
            errors="coerce",
        )

    df.insert(
        0,
        "Company",
        company_from_name(file),
    )

    reported = (
        pd.to_numeric(
            df["Reported"],
            errors="coerce",
        )
        if "Reported" in df.columns
        else pd.Series(
            np.nan,
            index=df.index,
        )
    )

    df["ObservationType"] = np.where(
        reported.notna(),
        "Realized",
        "ForwardEstimate",
    )

    df["SourceFile"] = file.name

    return df


# ============================================================
# CURRENT PEER COMPS PARSER
# ============================================================

def parse_peer_comps(
    file: Path,
) -> pd.DataFrame:

    wb = load_workbook(
        file,
        data_only=True,
        read_only=True,
    )

    ws = wb[wb.sheetnames[0]]

    rows = list(
        ws.iter_rows(
            values_only=True
        )
    )

    if not rows:

        raise ValueError(
            "Peer comps workbook is empty."
        )

    headers = [
        "Ticker"
    ]

    headers += [

        str(value).strip()
        if value is not None
        else f"Field_{i}"

        for i, value
        in enumerate(
            rows[0][1:],
            start=1,
        )
    ]

    data = []

    for row in rows[1:]:

        if not row:
            continue

        if row[0] is None:
            continue

        values = [
            str(row[0]).strip()
        ]

        values += [

            clean_scalar(value)

            for value
            in row[
                1:len(headers)
            ]
        ]

        data.append(values)

    df = pd.DataFrame(
        data,
        columns=headers,
    )

    df["Company"] = (

        df["Ticker"]

        .apply(
            lambda ticker:
                company_from_name(
                    Path(str(ticker))
                )
        )
    )

    order = [
        "Company",
        "Ticker",
    ]

    order += [

        column

        for column
        in df.columns

        if column not in {
            "Company",
            "Ticker",
        }
    ]

    return df[order]


# ============================================================
# QUALITY REPORT HELPER
# ============================================================

def quality_row(
    name: str,
    df: pd.DataFrame,
    key_cols=None,
):

    key_cols = key_cols or []

    value_col = (
        "Value"
        if "Value" in df.columns
        else None
    )

    missing_pct = (

        float(
            df[value_col]
            .isna()
            .mean()
            * 100
        )

        if (
            value_col
            and len(df)
        )

        else np.nan
    )

    duplicate_rows = (

        int(
            df
            .duplicated(
                key_cols
            )
            .sum()
        )

        if (
            key_cols
            and all(
                column in df.columns
                for column in key_cols
            )
        )

        else 0
    )

    return {
        "Dataset":
            name,

        "Rows":
            len(df),

        "Columns":
            len(df.columns),

        "Companies":
            (
                int(
                    df["Company"]
                    .nunique()
                )
                if "Company" in df.columns
                else np.nan
            ),

        "MissingValuePct":
            missing_pct,

        "DuplicateKeyRows":
            duplicate_rows,
    }


# ============================================================
# CROSS-FILE CONSISTENCY
#
# Compare duplicated Bloomberg Revenue / EBITDA values
# between Highlights and Income Statement exports.
# ============================================================

def build_consistency(
    fundamentals: pd.DataFrame,
    income: pd.DataFrame,
) -> pd.DataFrame:

    fields = [
        "SALES_REV_TURN",
        "EBITDA",
    ]

    f = fundamentals[
        (
            fundamentals["PeriodType"]
            == "Actual"
        )
        &
        fundamentals["FieldMnemonic"]
        .isin(fields)
    ].copy()

    i = income[
        (
            income["PeriodType"]
            == "Actual"
        )
        &
        income["FieldMnemonic"]
        .isin(fields)
    ].copy()

    f["NumericValue"] = pd.to_numeric(
        f["Value"],
        errors="coerce",
    )

    i["NumericValue"] = pd.to_numeric(
        i["Value"],
        errors="coerce",
    )

    f = f[
        f["NumericValue"].notna()
    ]

    i = i[
        i["NumericValue"].notna()
    ]

    # Exclude margin rows using same Bloomberg mnemonic.
    f = f[
        ~f["Metric"]
        .str.contains(
            "margin",
            case=False,
            na=False,
        )
    ]

    i = i[
        ~i["Metric"]
        .str.contains(
            "margin",
            case=False,
            na=False,
        )
    ]

    left = (

        f.sort_values(
            [
                "Company",
                "FiscalYear",
            ]
        )

        .drop_duplicates(
            [
                "Company",
                "FieldMnemonic",
                "FiscalYear",
            ]
        )
    )

    right = (

        i.sort_values(
            [
                "Company",
                "FiscalYear",
            ]
        )

        .drop_duplicates(
            [
                "Company",
                "FieldMnemonic",
                "FiscalYear",
            ]
        )
    )

    merged = left.merge(

        right,

        on=[
            "Company",
            "FieldMnemonic",
            "FiscalYear",
        ],

        suffixes=(
            "_Highlights",
            "_Income",
        ),

        how="inner",
    )

    if merged.empty:

        return pd.DataFrame(
            columns=[
                "Company",
                "FieldMnemonic",
                "FiscalYear",
                "HighlightsValue",
                "IncomeStatementValue",
                "AbsoluteDifference",
                "RelativeDifference",
                "Status",
            ]
        )

    a = pd.to_numeric(
        merged[
            "NumericValue_Highlights"
        ],
        errors="coerce",
    )

    b = pd.to_numeric(
        merged[
            "NumericValue_Income"
        ],
        errors="coerce",
    )

    absolute_difference = (
        a - b
    ).abs()

    denominator = np.maximum(

        np.maximum(
            a.abs(),
            b.abs(),
        ),

        1.0,
    )

    relative_difference = (
        absolute_difference
        / denominator
    )

    return pd.DataFrame(
        {
            "Company":
                merged["Company"],

            "FieldMnemonic":
                merged["FieldMnemonic"],

            "FiscalYear":
                merged["FiscalYear"],

            "HighlightsValue":
                a,

            "IncomeStatementValue":
                b,

            "AbsoluteDifference":
                absolute_difference,

            "RelativeDifference":
                relative_difference,

            "Status":
                np.where(
                    relative_difference
                    <= 0.005,
                    "PASS",
                    "REVIEW",
                ),
        }
    )


# ============================================================
# ANOMALY CANDIDATES
#
# These are audit FLAGS, not automatic errors.
# ============================================================

def anomaly_flags(
    statement_frames,
) -> pd.DataFrame:

    flags = []

    for dataset, df in statement_frames.items():

        if df.empty:
            continue

        actual = df[
            df["PeriodType"]
            == "Actual"
        ].copy()

        actual["NumericValue"] = pd.to_numeric(
            actual["Value"],
            errors="coerce",
        )

        actual = actual[
            actual["NumericValue"]
            .notna()
            &
            actual["FiscalYear"]
            .notna()
        ]

        grouped = actual.groupby(
            [
                "Company",
                "FieldMnemonic",
                "Metric",
            ],
            dropna=False,
        )

        for (
            company,
            mnemonic,
            metric,
        ), group in grouped:

            group = group.sort_values(
                "FiscalYear"
            )

            values = (
                group["NumericValue"]
                .to_numpy()
            )

            years = (
                group["FiscalYear"]
                .to_numpy()
            )

            for index in range(
                1,
                len(group),
            ):

                previous = values[
                    index - 1
                ]

                current = values[
                    index
                ]

                if (
                    not np.isfinite(previous)
                    or not np.isfinite(current)
                ):
                    continue

                sign_flip = (
                    previous * current < 0
                )

                if abs(previous) > 1e-9:

                    magnitude_ratio = abs(
                        current / previous
                    )

                elif abs(current) > 1e-9:

                    magnitude_ratio = np.inf

                else:

                    magnitude_ratio = 1

                extreme_jump = (
                    magnitude_ratio >= 5
                )

                if not (
                    sign_flip
                    or extreme_jump
                ):
                    continue

                if (
                    sign_flip
                    and extreme_jump
                ):

                    flag_type = (
                        "SIGN_FLIP_AND_JUMP"
                    )

                elif sign_flip:

                    flag_type = (
                        "SIGN_FLIP"
                    )

                else:

                    flag_type = (
                        "MAGNITUDE_JUMP"
                    )

                flags.append(
                    {
                        "Dataset":
                            dataset,

                        "Company":
                            company,

                        "FieldMnemonic":
                            mnemonic,

                        "Metric":
                            metric,

                        "PreviousFiscalYear":
                            years[index - 1],

                        "CurrentFiscalYear":
                            years[index],

                        "PreviousValue":
                            previous,

                        "CurrentValue":
                            current,

                        "MagnitudeRatio":
                            magnitude_ratio,

                        "SignFlip":
                            sign_flip,

                        "ExtremeMagnitudeJump":
                            extreme_jump,

                        "FlagType":
                            flag_type,
                    }
                )

    return pd.DataFrame(flags)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 64)
    print(" PHARMAQUANT RESEARCH LAB")
    print(" PYTHON PHASE 01 - FUNDAMENTAL DATA AUDIT")
    print("=" * 64)

    # ========================================================
    # 1. FILE DISCOVERY
    # ========================================================

    files_by_type = {}

    inventory_rows = []

    for (
        source_type,
        folder,
    ) in FOLDERS.items():

        files = (
            sorted(
                folder.glob("*.xlsx")
            )
            +
            sorted(
                folder.glob("*.xlsm")
            )
        )

        files_by_type[
            source_type
        ] = files

        inventory_rows.extend(
            workbook_inventory(
                files,
                source_type,
            )
        )

    inventory = pd.DataFrame(
        inventory_rows
    )

    inventory.to_csv(
        RESULTS
        / "Python_Workbook_Inventory.csv",
        index=False,
    )

    print("\nFile discovery:")

    for (
        source_type,
        files,
    ) in files_by_type.items():

        print(
            f"  "
            f"{source_type:20s} "
            f"{len(files):2d} files"
        )


    # ========================================================
    # 2. FINANCIAL STATEMENTS
    # ========================================================

    statement_outputs = {}

    statement_types = [
        "fundamentals",
        "income_statement",
        "balance_sheet",
        "cash_flow",
    ]

    for source_type in statement_types:

        blocks = []

        for file in files_by_type[
            source_type
        ]:

            try:

                block = parse_statement(
                    file,
                    source_type,
                )

                blocks.append(block)

            except Exception as exc:

                print(
                    f"WARNING: "
                    f"{file.name}: "
                    f"{exc}"
                )

        if blocks:

            statement_outputs[
                source_type
            ] = pd.concat(
                blocks,
                ignore_index=True,
            )

        else:

            statement_outputs[
                source_type
            ] = pd.DataFrame()

    fundamentals = (
        statement_outputs[
            "fundamentals"
        ]
    )

    income = (
        statement_outputs[
            "income_statement"
        ]
    )

    balance = (
        statement_outputs[
            "balance_sheet"
        ]
    )

    cash = (
        statement_outputs[
            "cash_flow"
        ]
    )


    # ========================================================
    # SAVE STANDARDIZED LONG-FORM DATA
    # ========================================================

    if not fundamentals.empty:

        fundamentals.to_csv(
            PROCESSED
            / "peer_fundamentals_long.csv",
            index=False,
        )

    if not income.empty:

        income.to_csv(
            PROCESSED
            / "peer_income_statement_long.csv",
            index=False,
        )

    if not balance.empty:

        balance.to_csv(
            PROCESSED
            / "peer_balance_sheet_long.csv",
            index=False,
        )

    if not cash.empty:

        cash.to_csv(
            PROCESSED
            / "peer_cash_flow_long.csv",
            index=False,
        )


    # ========================================================
    # 3. HISTORICAL VALUATION
    # ========================================================

    valuation_blocks = []

    for file in files_by_type[
        "valuation"
    ]:

        try:

            valuation_blocks.append(
                parse_valuation(file)
            )

        except Exception as exc:

            print(
                f"WARNING valuation: "
                f"{file.name}: "
                f"{exc}"
            )

    if valuation_blocks:

        valuation = pd.concat(
            valuation_blocks,
            ignore_index=True,
        )

    else:

        valuation = pd.DataFrame()

    if not valuation.empty:

        valuation = (
            valuation
            .sort_values(
                [
                    "Date",
                    "ValuationMetric",
                ]
            )
        )

        valuation.to_csv(
            PROCESSED
            / "glenmark_valuation_history_long.csv",
            index=False,
        )

        valuation_wide = (

            valuation

            .pivot_table(
                index=[
                    "Company",
                    "Date",
                    "Price",
                ],

                columns=
                    "ValuationMetric",

                values=
                    "Value",

                aggfunc=
                    "first",
            )

            .reset_index()
        )

        valuation_wide.columns.name = None

        valuation_wide.to_csv(
            PROCESSED
            / "glenmark_valuation_history.csv",
            index=False,
        )


    # ========================================================
    # 4. EARNINGS SURPRISES
    # ========================================================

    surprise_blocks = []

    for file in files_by_type[
        "earnings_surprises"
    ]:

        try:

            surprise_blocks.append(
                parse_earnings_surprises(
                    file
                )
            )

        except Exception as exc:

            print(
                f"WARNING surprises: "
                f"{file.name}: "
                f"{exc}"
            )

    if surprise_blocks:

        surprises = pd.concat(
            surprise_blocks,
            ignore_index=True,
        )

    else:

        surprises = pd.DataFrame()

    if not surprises.empty:

        surprises.to_csv(
            PROCESSED
            / "glenmark_earnings_surprises_clean.csv",
            index=False,
        )


    # ========================================================
    # 5. PEER COMPS SNAPSHOT
    # ========================================================

    comp_blocks = []

    for file in files_by_type[
        "peer_comps"
    ]:

        try:

            comp_blocks.append(
                parse_peer_comps(file)
            )

        except Exception as exc:

            print(
                f"WARNING peer comps: "
                f"{file.name}: "
                f"{exc}"
            )

    if comp_blocks:

        peer_comps = pd.concat(
            comp_blocks,
            ignore_index=True,
        )

    else:

        peer_comps = pd.DataFrame()

    if not peer_comps.empty:

        peer_comps.to_csv(
            PROCESSED
            / "peer_comps_snapshot_clean.csv",
            index=False,
        )


    # ========================================================
    # 6. DATA QUALITY REPORT
    # ========================================================

    quality = []

    if not fundamentals.empty:

        quality.append(
            quality_row(
                "Fundamentals History",
                fundamentals,
                [
                    "Company",
                    "Metric",
                    "FieldMnemonic",
                    "PeriodLabel",
                ],
            )
        )

    if not income.empty:

        quality.append(
            quality_row(
                "Income Statement",
                income,
                [
                    "Company",
                    "Metric",
                    "FieldMnemonic",
                    "PeriodLabel",
                ],
            )
        )

    if not balance.empty:

        quality.append(
            quality_row(
                "Balance Sheet",
                balance,
                [
                    "Company",
                    "Metric",
                    "FieldMnemonic",
                    "PeriodLabel",
                ],
            )
        )

    if not cash.empty:

        quality.append(
            quality_row(
                "Cash Flow",
                cash,
                [
                    "Company",
                    "Metric",
                    "FieldMnemonic",
                    "PeriodLabel",
                ],
            )
        )

    if not valuation.empty:

        quality.append(
            quality_row(
                "Historical Valuation",
                valuation,
                [
                    "Company",
                    "Date",
                    "ValuationMetric",
                ],
            )
        )

    if not surprises.empty:

        quality.append(
            {
                "Dataset":
                    "Earnings Surprises",

                "Rows":
                    len(surprises),

                "Columns":
                    len(
                        surprises.columns
                    ),

                "Companies":
                    surprises[
                        "Company"
                    ].nunique(),

                "MissingValuePct":
                    float(
                        surprises[
                            "Reported"
                        ]
                        .isna()
                        .mean()
                        * 100
                    )
                    if "Reported"
                    in surprises.columns
                    else np.nan,

                "DuplicateKeyRows":
                    int(
                        surprises
                        .duplicated(
                            [
                                "Company",
                                "Ann Date",
                                "Per",
                            ]
                        )
                        .sum()
                    )
                    if "Per"
                    in surprises.columns
                    else 0,
            }
        )

    if not peer_comps.empty:

        numeric_columns = [

            column

            for column
            in peer_comps.columns

            if column not in {
                "Company",
                "Ticker",
            }
        ]

        numeric_block = (

            peer_comps[
                numeric_columns
            ]

            .apply(
                pd.to_numeric,
                errors="coerce",
            )
        )

        quality.append(
            {
                "Dataset":
                    "Peer Comps Snapshot",

                "Rows":
                    len(peer_comps),

                "Columns":
                    len(
                        peer_comps.columns
                    ),

                "Companies":
                    peer_comps[
                        "Company"
                    ].nunique(),

                "MissingValuePct":
                    float(
                        numeric_block
                        .isna()
                        .mean()
                        .mean()
                        * 100
                    ),

                "DuplicateKeyRows":
                    int(
                        peer_comps
                        .duplicated(
                            ["Ticker"]
                        )
                        .sum()
                    ),
            }
        )

    quality_df = pd.DataFrame(
        quality
    )

    quality_df.to_csv(
        RESULTS
        / "Python_Fundamental_Data_Quality_Report.csv",
        index=False,
    )


    # ========================================================
    # 7. CROSS-FILE CONSISTENCY
    # ========================================================

    if (
        not fundamentals.empty
        and not income.empty
    ):

        consistency = (
            build_consistency(
                fundamentals,
                income,
            )
        )

    else:

        consistency = pd.DataFrame()

    consistency.to_csv(
        RESULTS
        / "Python_Cross_File_Consistency.csv",
        index=False,
    )


    # ========================================================
    # 8. ANOMALY CANDIDATES
    # ========================================================

    anomalies = anomaly_flags(
        statement_outputs
    )

    anomalies.to_csv(
        RESULTS
        / "Python_Fundamental_Anomaly_Flags.csv",
        index=False,
    )


    # ========================================================
    # 9. DATA READINESS SCORE
    #
    # HEURISTIC ONLY - NOT A STATISTICAL PROBABILITY
    # ========================================================

    expected_total = sum(
        EXPECTED_COUNTS.values()
    )

    actual_total = sum(

        min(
            len(
                files_by_type[key]
            ),
            EXPECTED_COUNTS[key],
        )

        for key
        in EXPECTED_COUNTS
    )

    file_coverage = (

        actual_total
        / expected_total

        if expected_total

        else 0
    )


    if consistency.empty:

        consistency_pass_rate = 0

    else:

        consistency_pass_rate = float(

            (
                consistency[
                    "Status"
                ]
                == "PASS"
            )

            .mean()
        )


    peer_coverage = 0

    if not peer_comps.empty:

        requested_columns = [

            column

            for column
            in peer_comps.columns

            if column not in {
                "Company",
                "Ticker",
            }
        ]

        peer_coverage = float(

            peer_comps[
                requested_columns
            ]

            .apply(
                pd.to_numeric,
                errors="coerce",
            )

            .notna()
            .mean()
            .mean()
        )


    valuation_score = 0

    if not valuation.empty:

        counts = (

            valuation

            .groupby(
                "ValuationMetric"
            )["Date"]

            .nunique()
        )

        valuation_score = (

            float(
                (
                    counts >= 50
                ).mean()
            )

            if len(counts)

            else 0
        )


    readiness_score = (

        60 * file_coverage

        + 25
        * consistency_pass_rate

        + 10
        * peer_coverage

        + 5
        * valuation_score
    )


    if readiness_score >= 90:

        readiness_status = (
            "READY"
        )

    elif readiness_score >= 80:

        readiness_status = (
            "READY WITH AUDIT FLAGS"
        )

    else:

        readiness_status = (
            "REVIEW REQUIRED"
        )


    readiness = pd.DataFrame(
        [
            {
                "FileCoveragePct":
                    100
                    * file_coverage,

                "CrossFileConsistencyPassPct":
                    100
                    * consistency_pass_rate,

                "PeerCompsNumericCoveragePct":
                    100
                    * peer_coverage,

                "ValuationSeriesCoveragePct":
                    100
                    * valuation_score,

                "DataReadinessScore":
                    readiness_score,

                "Status":
                    readiness_status,

                "Note":
                    (
                        "Heuristic readiness "
                        "score; not a statistical "
                        "probability."
                    ),
            }
        ]
    )


    readiness.to_csv(
        RESULTS
        / "Python_Data_Readiness_Scorecard.csv",
        index=False,
    )


    # ========================================================
    # 10. CONSOLE SUMMARY
    # ========================================================

    print("\n" + "=" * 64)
    print(" PYTHON PHASE 01 SUMMARY")
    print("=" * 64)

    print(
        f"Fundamental rows parsed:     "
        f"{len(fundamentals):,}"
    )

    print(
        f"Income statement rows:       "
        f"{len(income):,}"
    )

    print(
        f"Balance sheet rows:          "
        f"{len(balance):,}"
    )

    print(
        f"Cash-flow rows:              "
        f"{len(cash):,}"
    )

    print(
        f"Valuation observations:      "
        f"{len(valuation):,}"
    )

    print(
        f"Earnings-surprise rows:      "
        f"{len(surprises):,}"
    )

    print(
        f"Peer-comp companies:         "
        f"{len(peer_comps):,}"
    )


    if not consistency.empty:

        print(
            f"Cross-file consistency:      "
            f"{(consistency['Status'] == 'PASS').mean()*100:.1f}% PASS"
        )


    print(
        f"Anomaly candidates flagged:  "
        f"{len(anomalies):,}"
    )

    print(
        f"Data readiness score:        "
        f"{readiness_score:.1f} / 100"
    )

    print(
        f"STATUS:                      "
        f"{readiness_status}"
    )


    print("\nKey outputs:")

    print(
        "  data/processed/"
        "peer_fundamentals_long.csv"
    )

    print(
        "  data/processed/"
        "peer_income_statement_long.csv"
    )

    print(
        "  data/processed/"
        "peer_balance_sheet_long.csv"
    )

    print(
        "  data/processed/"
        "peer_cash_flow_long.csv"
    )

    print(
        "  data/processed/"
        "glenmark_valuation_history.csv"
    )

    print(
        "  data/processed/"
        "glenmark_earnings_surprises_clean.csv"
    )

    print(
        "  data/processed/"
        "peer_comps_snapshot_clean.csv"
    )

    print(
        "  results/"
        "Python_Fundamental_Data_Quality_Report.csv"
    )

    print(
        "  results/"
        "Python_Cross_File_Consistency.csv"
    )

    print(
        "  results/"
        "Python_Fundamental_Anomaly_Flags.csv"
    )

    print(
        "  results/"
        "Python_Data_Readiness_Scorecard.csv"
    )

    print("\nNEXT:")

    print(
        "Python Phase 02 - "
        "Peer Fundamental Analytics & KPI Engine"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()