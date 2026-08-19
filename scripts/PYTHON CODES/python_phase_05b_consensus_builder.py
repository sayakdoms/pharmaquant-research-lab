from pathlib import Path
import pandas as pd
import numpy as np

print("=" * 76)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 05B - ANALYST CONSENSUS EXTRACTION & VALIDATION")
print("=" * 76)

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
ROOT = Path.cwd()
processed_dir = ROOT / "data" / "processed"
results_dir = ROOT / "results"

processed_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Manually curated Bloomberg consensus snapshot
# Source: Bloomberg earnings-estimate / analyst-coverage screenshots
# -------------------------------------------------------------------
snapshot_date = "2026-08-19"

records = [
    {
        "Company": "Glenmark",
        "Ticker": "GNP",
        "SnapshotDate": snapshot_date,
        "CurrentPrice": 2305.00,
        "ConsensusTargetPrice": 2417.04,
        "BuyCount": 9,
        "HoldCount": 2,
        "SellCount": 0,
        "SourceType": "Bloomberg screenshot transcription",
        "ValidationStatus": "MANUALLY_VALIDATED"
    },
    {
        "Company": "Sun Pharma",
        "Ticker": "SUNP",
        "SnapshotDate": snapshot_date,
        "CurrentPrice": 1875.10,
        "ConsensusTargetPrice": 2189.44,
        "BuyCount": 36,
        "HoldCount": 1,
        "SellCount": 4,
        "SourceType": "Bloomberg screenshot transcription",
        "ValidationStatus": "MANUALLY_VALIDATED"
    },
    {
        "Company": "Cipla",
        "Ticker": "CIPLA",
        "SnapshotDate": snapshot_date,
        "CurrentPrice": 1431.10,
        "ConsensusTargetPrice": 1515.62,
        "BuyCount": 26,
        "HoldCount": 9,
        "SellCount": 6,
        "SourceType": "Bloomberg screenshot transcription",
        "ValidationStatus": "MANUALLY_VALIDATED"
    },
    {
        "Company": "Dr Reddy's",
        "Ticker": "DRRD",
        "SnapshotDate": snapshot_date,
        "CurrentPrice": 1178.80,
        "ConsensusTargetPrice": 1256.63,
        "BuyCount": 16,
        "HoldCount": 10,
        "SellCount": 16,
        "SourceType": "Bloomberg screenshot transcription",
        "ValidationStatus": "MANUALLY_VALIDATED"
    },
    {
        "Company": "Lupin",
        "Ticker": "LUPIN",
        "SnapshotDate": snapshot_date,
        "CurrentPrice": 2232.00,
        "ConsensusTargetPrice": 2516.84,
        "BuyCount": 21,
        "HoldCount": 11,
        "SellCount": 9,
        "SourceType": "Bloomberg screenshot transcription",
        "ValidationStatus": "MANUALLY_VALIDATED"
    }
]

df = pd.DataFrame(records)

# Compatibility alias required by Phase 05
df["TargetPrice"] = df["ConsensusTargetPrice"]

# -------------------------------------------------------------------
# Derived fields
# -------------------------------------------------------------------
df["AnalystCount"] = df["BuyCount"] + df["HoldCount"] + df["SellCount"]
df["TargetPriceUpside"] = (df["ConsensusTargetPrice"] / df["CurrentPrice"]) - 1.0

df["BuyShare"] = df["BuyCount"] / df["AnalystCount"]
df["HoldShare"] = df["HoldCount"] / df["AnalystCount"]
df["SellShare"] = df["SellCount"] / df["AnalystCount"]

# Weighted sentiment score:
# Buy = 1.0, Hold = 0.5, Sell = 0.0
df["AnalystConsensusScore"] = (
    (df["BuyShare"] * 1.0) +
    (df["HoldShare"] * 0.5) +
    (df["SellShare"] * 0.0)
) * 100.0

def classify_recommendation(row):
    if row["BuyShare"] >= 0.70 and row["SellShare"] <= 0.10:
        return "STRONG POSITIVE CONSENSUS"
    elif row["BuyShare"] >= 0.50:
        return "POSITIVE CONSENSUS"
    elif row["SellShare"] >= 0.35:
        return "DIVIDED / CAUTIOUS CONSENSUS"
    else:
        return "MIXED CONSENSUS"

df["ConsensusProfile"] = df.apply(classify_recommendation, axis=1)

# -------------------------------------------------------------------
# Validation
# -------------------------------------------------------------------
validation_flags = []

for _, row in df.iterrows():
    issues = []

    if row["AnalystCount"] <= 0:
        issues.append("Invalid analyst count")
    if row["CurrentPrice"] <= 0:
        issues.append("Invalid current price")
    if row["ConsensusTargetPrice"] <= 0:
        issues.append("Invalid target price")
    if abs((row["BuyShare"] + row["HoldShare"] + row["SellShare"]) - 1.0) > 1e-9:
        issues.append("Recommendation shares do not sum to 1")
    if row["BuyCount"] < 0 or row["HoldCount"] < 0 or row["SellCount"] < 0:
        issues.append("Negative recommendation count")

    validation_flags.append({
        "Company": row["Company"],
        "Ticker": row["Ticker"],
        "ValidationPassed": len(issues) == 0,
        "Issues": "; ".join(issues) if issues else "NONE"
    })

validation_df = pd.DataFrame(validation_flags)

# -------------------------------------------------------------------
# Save outputs
# -------------------------------------------------------------------
output_csv = processed_dir / "peer_consensus_snapshot_clean.csv"
validation_csv = results_dir / "Consensus_Snapshot_Validation.csv"
summary_csv = results_dir / "Consensus_Snapshot_Summary.csv"

df.to_csv(output_csv, index=False)
validation_df.to_csv(validation_csv, index=False)

summary = df[[
    "Company", "Ticker", "CurrentPrice", "ConsensusTargetPrice",
    "TargetPriceUpside", "BuyCount", "HoldCount", "SellCount",
    "AnalystCount", "BuyShare", "HoldShare", "SellShare",
    "AnalystConsensusScore", "ConsensusProfile"
]].copy()

summary.to_csv(summary_csv, index=False)

# -------------------------------------------------------------------
# Console reporting
# -------------------------------------------------------------------
print("\nCONSENSUS SNAPSHOT EXTRACTED\n")
display_cols = [
    "Company", "CurrentPrice", "ConsensusTargetPrice", "TargetPriceUpside",
    "BuyCount", "HoldCount", "SellCount", "AnalystCount", "AnalystConsensusScore"
]
print(df[display_cols].to_string(index=False))

print("\n" + "=" * 76)
print(" PHASE 05B COMPLETE")
print("=" * 76)

print(f"Companies captured:        {len(df)}")
print(f"Average upside:            {df['TargetPriceUpside'].mean() * 100:.2f} %")
print(f"Highest target upside:     {df.loc[df['TargetPriceUpside'].idxmax(), 'Company']}")
print(f"Top consensus strength:    {df.loc[df['AnalystConsensusScore'].idxmax(), 'Company']}")

print("\nOutputs saved:")
print(f"  {output_csv}")
print(f"  {validation_csv}")
print(f"  {summary_csv}")

print("\nNEXT:")
print("Re-run Python Phase 05 to unlock target-price upside and recommendation analytics.")