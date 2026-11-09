"""Week 7: sequential IQR filtering of key numeric fields.

Run python src/week7.py to filter the Week 6 featured Residential CSVs.
Outputs go to data/processed/week7. Import the two functions to use other
DataFrames or columns; importing this module does not read or write files.
"""
from pathlib import Path
import argparse
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data/processed/week6"
OUTPUT_DIR = PROJECT_ROOT / "data/processed/week7"


def show_outlier(df, column):
    """Return outliers found sequentially for a column or ordered column list.

    Each step recalculates 1.5 * IQR bounds on the remaining rows.
    Missing values are excluded before the next step but are not outliers.
    """
    columns = [column] if isinstance(column, str) else column
    remaining = df.copy()
    outliers = []

    for name in columns:
        Q1 = remaining[name].quantile(0.25)
        Q3 = remaining[name].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers.append(remaining[(remaining[name] < lower) | (remaining[name] > upper)])
        remaining = remaining[(remaining[name] >= lower) & (remaining[name] <= upper)]

    return pd.concat(outliers) if outliers else df.iloc[:0].copy()


def outlier_filter(df, column):
    """Filter a column or ordered column list without changing the input.

    Recalculate 1.5 * IQR bounds after each step and retain boundary values.
    Missing values in selected columns are removed. An empty list returns a copy.
    """
    columns = [column] if isinstance(column, str) else column
    filtered = df.copy()

    for name in columns:
        Q1 = filtered[name].quantile(0.25)
        Q3 = filtered[name].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        filtered = filtered[(filtered[name] >= lower) & (filtered[name] <= upper)]

    return filtered


def main(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR, columns=None):
    """Run the example workflow and return outlier and filtered tables.

    Results are keyed by 'listings' and 'sold', each containing 'outliers'
    and 'filtered' DataFrames. Save the filtered tables to output_dir.
    Display and save a Markdown comparison report after processing both files.
    By default filter ClosePrice, LivingArea, then DaysOnMarket. Pass columns
    as a column name or ordered list to override those example fields.
    Use show_outlier or outlier_filter directly for other fields or frames.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = ["ClosePrice", "LivingArea", "DaysOnMarket"]
    columns = [columns] if isinstance(columns, str) else list(columns)
    results = {}
    size_rows = []
    median_sections = []
    for label in ["listings", "sold"]:
        source = pd.read_csv(
            input_dir / f"{label}_residential_featured.csv",
            dtype={"ListingKey": "string", "ListingId": "string", "PostalCode": "string"},
            low_memory=False,
        )
        outliers = show_outlier(source, columns)
        filtered = outlier_filter(source, columns)
        results[label] = {"outliers": outliers, "filtered": filtered}
        filtered.to_csv(output_dir / f"{label}_residential_filtered.csv", index=False)
        print(f"{label}: before={len(source):,}; outliers={len(outliers):,}; "
              f"removed={len(source) - len(filtered):,}; after={len(filtered):,}")

        removed = len(source) - len(filtered)
        percent = f"{removed / len(source):.2%}" if len(source) else "N/A"
        size_rows.append(
            f"| {label.title()} | {len(source):,} | {len(filtered):,} | "
            f"{removed:,} ({percent}) |"
        )
        if columns:
            median_sections.extend([
                f"### {label.title()} median values", "",
                "| Measure | Before | After | Change |",
                "|---|---:|---:|---:|",
            ])
        for column in columns:
            before = source[column].median()
            after = filtered[column].median()
            change = (
                f"{(after - before) / abs(before):+.2%}"
                if pd.notna(before) and pd.notna(after) and before != 0 else "N/A"
            )
            prefix = "$" if column == "ClosePrice" else ""
            before_text = f"{prefix}{before:,.2f}" if pd.notna(before) else "—"
            after_text = f"{prefix}{after:,.2f}" if pd.notna(after) else "—"
            median_sections.append(
                f"| {column} | {before_text} | {after_text} | {change} |"
            )
        median_sections.append("")

    fields = ", ".join(f"`{column}`" for column in columns) or "None (no filtering)"
    report = "\n".join([
        "## Week 7: Before and After IQR Filtering", "",
        f"Fields in filtering order: {fields}.", "",
        "| Dataset | Before | After | Removed |",
        "|---|---:|---:|---:|", *size_rows, "", *median_sections,
        "Changes reflect the combined effect of sequential 1.5 × IQR filtering. "
        "Removed counts also include missing values in selected fields; "
        "missing values are not included in the outlier tables. "
        "Percentage changes are N/A when the baseline is zero or a value is missing.",
        "",
    ])
    (output_dir / "week7_filtering_report.md").write_text(report, encoding="utf-8")
    try:
        from IPython import get_ipython
        from IPython.display import Markdown, display
        shell = get_ipython()
        in_notebook = shell is not None and hasattr(shell, "kernel")
    except ImportError:
        in_notebook = False
    if in_notebook:
        display(Markdown(report))
    else:
        print(report)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--columns", nargs="+", default=None)
    args = parser.parse_args()
    main(input_dir=args.input_dir, output_dir=args.output_dir, columns=args.columns)
