# California Real Estate Market Intelligence

**Python data preparation, geospatial enrichment, and Tableau analytics using CRMLS listing and closed-sale records.**

Developed during the **IDX Exchange Data Analyst Internship**, this project transforms monthly MLS exports into documented datasets for housing market analysis and competitive intelligence.

The workflow combines data validation, exploratory analysis, mortgage-rate enrichment, feature engineering, school district matching, and statistical filtering. Tableau dashboards explore pricing, selling conditions, listing activity, and agent and brokerage performance.

The accompanying market intelligence case study focuses on **San Diego County single-family residences**, with selected California counties used as comparison markets.

> **Data availability:** MLS source files and generated transaction datasets are excluded from this repository. Reproducing the analysis requires authorized access to the source data.

---

## Project Objectives

- Combine monthly listing and sold exports into consistent residential datasets.
- Identify missing values, invalid records, inconsistent dates, and geographic issues.
- Engineer interpretable housing market indicators.
- Add national mortgage-rate context and California school district attributes.
- Compare market behavior across locations, property types, and time periods.
- Analyze listing agents and offices by sales volume and closed units.
- Communicate findings through interactive dashboards and a concise market intelligence report.

## Tools and Technologies

| Tool | Application |
|---|---|
| Python and pandas | Data ingestion, transformation, validation, and aggregation |
| NumPy | Numeric calculations and distribution analysis |
| Matplotlib and Plotly | Histograms, boxplots, and exploratory visualizations |
| GeoPandas | Spatial matching of property coordinates to school districts |
| Jupyter and ipywidgets | Interactive exploration and monthly summary controls |
| Tableau | Market dashboards, maps, comparisons, and competitive analysis |
| Git and GitHub | Version control and project documentation |

## Data Sources and Scope

### MLS records

The project uses monthly CRMLS listing and sold CSV exports supplied through the IDX Exchange internship program. The upstream data pipeline uses the CoreLogic Trestle API.

Expected source filenames:

```text
CRMLSListingYYYYMM.csv
CRMLSSoldYYYYMM.csv
```

The scripts also recognize filenames ending in `_filled.csv`. Keep only one version of each dataset for each month to avoid loading overlapping exports.

The analysis reviewed for the San Diego case study spans **January 2024 through April 2026**. Actual coverage depends on the files available locally.

Week 1 selects available files beginning in January 2024 and ending no later than the most recently completed calendar month. It does not download missing months.

### Mortgage rates

[Freddie Mac’s 30-Year Fixed Rate Mortgage Average in the United States, distributed through FRED](https://fred.stlouisfed.org/series/MORTGAGE30US).

Weekly observations are averaged within each calendar month and joined to MLS records using the appropriate transaction date.

### School districts

[California School District Areas, 2024–25](https://data.ca.gov/dataset/california-school-district-areas-2024-25/resource/7dfaf005-58eb-45db-93b1-7aff091b2172).

Property coordinates are spatially matched to elementary, high school, and unified district boundaries.

## Repository Structure

```text
IDX-Exchange-Data-Analyst/
├── src/
│   ├── week1.py              # Monthly aggregation and Residential filtering
│   ├── week2.py              # Missing-value audits and exploratory analysis
│   ├── week3.py              # FRED mortgage-rate enrichment
│   ├── week4.py              # Weeks 4–5 cleaning, validation, and audit exports
│   ├── week6.py              # Features, school districts, and grouped summaries
│   └── week7.py              # Sequential IQR filtering and comparison report
├── data/
│   ├── public/
│   │   └── DistrictAreas2425/ # School district shapefile and companion files
│   ├── idxdata/
│   │   └── csv/              # Authorized monthly MLS exports; ignored by Git
│   └── processed/            # Generated datasets and reports; ignored by Git
├── notebook/                # Local exploratory notebooks; ignored by Git
├── .gitignore
└── README.md
```

`data/idxdata/`, `data/processed/`, and `notebook/` are local working directories and are not included in a fresh clone.

## Analysis Workflow

The weekly scripts form related branches rather than one strictly linear pipeline:

```text
Monthly MLS exports
├── Week 1: Residential aggregation
│   ├── Week 2: EDA and missing-value reports
│   └── Weeks 4–5: Cleaning and validation
│       ├── Tableau listing and closed-sales activity
│       └── Week 6: Features and school district enrichment
│           └── Week 7: IQR-filtered analysis datasets
│               └── Tableau pricing and competitive analysis
└── Week 3: Mortgage-rate enrichment of full monthly exports
```

### Week 1 — Monthly Aggregation

**Script:** `src/week1.py`

- Reads available monthly exports within the configured date range.
- Concatenates listing and sold files separately.
- Verifies that concatenation preserves row counts.
- Retains records where `PropertyType == "Residential"`.
- Saves combined residential datasets.

**Primary outputs:**

```text
data/processed/week1/listings_residential.csv
data/processed/week1/sold_residential.csv
```

### Week 2 — Exploratory Data Analysis

**Script:** `src/week2.py`

- Audits missing counts and percentages.
- Flags columns with more than 90% missing values.
- Reviews property types in the raw exports.
- Produces descriptive statistics, histograms, and boxplots.
- Examines days on market, asking versus closing prices, and county medians.
- Saves EDA datasets, summary tables, charts, and a written report.

Columns with high missingness are flagged for review rather than automatically deleted. No imputation, deduplication, or statistical outlier removal occurs at this stage.

Plot axes may show a restricted percentile range for readability; this does not remove those values from the saved EDA datasets.

### Week 3 — Mortgage-Rate Enrichment

**Script:** `src/week3.py`

- Retrieves `MORTGAGE30US` directly from FRED without an API key.
- Calculates monthly arithmetic means of weekly observations.
- Joins sold records using `CloseDate`.
- Joins listing records using `ListingContractDate`.
- Validates a many-to-one merge and unchanged row counts.
- Stops if transaction dates are invalid or mortgage-rate matches are missing.

This branch reads the full monthly exports independently. It does not apply the Week 1 Residential filter, and its outputs are not automatically merged into the later feature-engineering branch.

**Primary outputs:**

```text
data/processed/week3/sold_with_rates.csv
data/processed/week3/listings_with_rates.csv
data/processed/week3/mortgage_monthly.csv
data/processed/week3/merge_validation.csv
```

Mortgage rates are stored as percentages: `6.5` means **6.5%**.

### Weeks 4–5 — Cleaning and Validation

**Script:** `src/week4.py`

Cleaning uses explicit rules with before-and-after counts and audit files.

| Area | Implemented treatment |
|---|---|
| Numeric values | Removes nonpositive observed closing prices or living areas, and negative DOM, bedrooms, or bathrooms |
| Dates | Parses transaction dates and removes reversed observed timelines |
| Coordinates | Removes zero coordinates, positive longitudes, globally invalid coordinates, and complete coordinate pairs outside a coarse California bounding box |
| Missing values | Retains missing values unless a specific removal rule applies |
| Data types | Preserves identifiers as text and enforces nullable numeric types |
| Audit trail | Exports flagged records, validation summaries, schemas, and transformation notes |

The California screen is a rectangle, not an exact state boundary. Missing coordinates remain in the cleaned datasets and require consideration before mapping.

**Primary outputs:**

```text
data/processed/week4/listings_residential_clean.csv
data/processed/week4/sold_residential_clean.csv
data/processed/week4/audit/
data/processed/week4/row_counts.csv
data/processed/week4/week4_report.txt
```

### Week 6 — Feature Engineering and Spatial Enrichment

**Script:** `src/week6.py`

| Feature | Definition |
|---|---|
| `PriceRatio` | `ClosePrice / OriginalListPrice` |
| `PricePerSqft` | `ClosePrice / LivingArea` |
| `Year`, `Month`, `YrMo` | Derived from `CloseDate` |
| `ListtoContractDays` | `PurchaseContractDate - ListingContractDate` |
| `ContracttoCloseDays` | `CloseDate - PurchaseContractDate` |

The script also:

- Adds school district names, codes, boundary year, and match status.
- Preserves row counts during district enrichment.
- Flags missing, unmatched, invalid, or ambiguous spatial matches.
- Produces county-level descriptive statistics.
- Provides optional interactive monthly plots in Jupyter.

**Important:** Feature generation removes rows missing any generated feature, including listing records without the required closing information. These featured listing datasets therefore should not be used to count all new listings.

**Primary outputs:**

```text
data/processed/week6/listings_residential_featured.csv
data/processed/week6/sold_residential_featured.csv
data/processed/week6/district_match_summary.csv
data/processed/week6/feature_row_counts.csv
```

### Week 7 — Statistical Outlier Filtering

**Script:** `src/week7.py`

Applies the **1.5 × interquartile range rule** sequentially:

```text
IQR = Q3 - Q1
Lower bound = Q1 - 1.5 × IQR
Upper bound = Q3 + 1.5 × IQR
```

Default filtering order:

1. `ClosePrice`
2. `LivingArea`
3. `DaysOnMarket`

Bounds are recalculated using the remaining records after each step, so filtering order affects the result. Values on the boundaries are retained.

Reusable functions:

```python
show_outlier(df, column)
outlier_filter(df, column)
```

Both accept a single column name or an ordered list of columns.

The script saves filtered datasets and a Markdown comparison of dataset sizes and median values. Outlier tables are returned in memory; the current implementation does not export a full dataset with per-field outlier flags.

**Primary outputs:**

```text
data/processed/week7/listings_residential_filtered.csv
data/processed/week7/sold_residential_filtered.csv
data/processed/week7/week7_filtering_report.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nadang18/IDX-Exchange-Data-Analyst.git
cd IDX-Exchange-Data-Analyst
```

### 2. Create a Python environment

Use a modern Python environment with pandas 2.x or later.

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the packages used by the scripts and optional notebook tools:

```bash
python -m pip install --upgrade pip
python -m pip install "pandas>=2" numpy matplotlib plotly geopandas jupyterlab ipywidgets jinja2
```

The repository does not currently include a pinned dependency file. The command above provides a starting environment rather than an exact reproduction of a frozen software stack.

### 3. Add authorized source files

Place the monthly MLS exports in:

```text
data/idxdata/csv/
```

For Week 6, retain the school district shapefile and its companion files under:

```text
data/public/DistrictAreas2425/
```

### 4. Run the workflow

Run commands from the repository root.

```bash
# Aggregate Residential records
python src/week1.py

# Generate EDA datasets, reports, and chart files
# --no-plots prevents interactive windows from opening
python src/week2.py --no-plots

# Clean and validate the Week 1 datasets
python src/week4.py

# Engineer features and match school districts
python src/week6.py

# Produce IQR-filtered analysis datasets
python src/week7.py
```

Run mortgage-rate enrichment separately when needed:

```bash
python src/week3.py
```

Week 3 requires internet access to FRED.

### Optional: customize IQR fields

```bash
python src/week7.py --columns ClosePrice LivingArea DaysOnMarket PricePerSqft
```

Week 6 and Week 7 also accept `--input-dir` and `--output-dir` arguments.

Scripts write to their configured output directories and may replace previously generated files. Raw source files remain separate.

## Tableau Dashboard Suite

The Tableau analysis developed alongside this project includes:

| Dashboard | Main purpose |
|---|---|
| Prices and Value | Monthly median closing price and average price per square foot |
| Negotiation and Market Time | Average DOM and close-to-original-list ratio |
| Market Activity: Year-to-Year | Monthly new listings and closed sales across years |
| Comparative Listings | Listing and closed-sale comparisons across selected markets |
| Competitive Analysis | Listing-agent and office rankings by volume and units |
| ZIP Code Market Overview | Geographic patterns in median prices and homes sold |
| California County Overview | County price map and market snapshot |

Filters and controls vary by dashboard and include geography, property subtype, month, and ranking metric.

Tableau workbooks, published dashboard links, and the final report are not currently included in the tracked repository.

### Choosing the correct Tableau data source

| Analysis | Dataset |
|---|---|
| New listings | Week 4 cleaned listings, grouped by `ListingContractDate` |
| Closed-sale activity | Week 4 cleaned sold records, grouped by `CloseDate` |
| Filtered pricing and selling-condition analysis | Week 7 filtered sold records |
| Agent and office rankings in the current analysis | Week 7 filtered sold records |

Some Tableau pricing sheets apply additional metric-specific IQR filters to `PricePerSqft` or `PriceRatio`. Those worksheet filters are separate from the default Week 7 Python filtering.

## Metric Definitions

| Metric | Definition and interpretation |
|---|---|
| Median close price | Median `ClosePrice` among eligible sold records |
| Average DOM | Mean of the source `DaysOnMarket` field |
| Average PPSF | Mean of transaction-level `ClosePrice / LivingArea` |
| Average close-to-original-list ratio | Mean of transaction-level `ClosePrice / OriginalListPrice` |
| New listings | Distinct `ListingKey` count by listing contract month |
| Closed units | Distinct `ListingKey` count by closing month |
| Sales volume | Sum of `ClosePrice` within the selected dataset and filters |

A ratio above 100% indicates closing above the original asking price; below 100% indicates closing below it. The average ratio is not the percentage of homes selling above asking.

## San Diego County Case Study

The report focuses on **SingleFamilyResidence records in San Diego County** and addresses:

- **Market overview:** median price trends and selling time.
- **Pricing trends:** price per square foot and negotiation outcomes.
- **Market activity:** new listings, closed units, and transaction volume.
- **Competitive landscape:** leading listing agents and offices.
- **Key takeaways:** three to five evidence-based findings.

Selected comparison counties provide context. Comparisons should use consistent periods, property definitions, and filtering methods.

External market reports can help interpret the results, but their figures may differ because of MLS coverage, property classifications, aggregation methods, and outlier treatment.

## Data Quality and Interpretation

- **Filtered results describe a selected sample.** IQR filtering can exclude legitimate luxury or unusual properties and change reported market statistics.
- **The scripts do not deduplicate transactions.** Distinct-key unit counts reduce repeated-key inflation, but repeated records can still affect means and summed sales volume.
- **January 2026 listing coverage requires review.** The available export contains an unusually low listing count; it should not be interpreted as a confirmed market collapse.
- **New listings minus closed sales is not inventory.** These flows do not account for withdrawals, cancellations, pending transactions, or timing differences.
- **School boundaries are fixed to 2024–25.** Applying them to other transaction years does not establish historical district membership.
- **Geographic attributes require validation.** Coordinate screening does not guarantee that county, city, and ZIP fields agree.
- **Partial years require matched comparisons.** January–April 2026 should be compared with January–April in prior years.
- **Mortgage-rate relationships are descriptive.** Joining a national rate series does not establish that rates caused a local price change.
- **Agent names and office labels are source attributes.** Name-based grouping may merge different people or split entities whose names changed.

## Validation and Audit Outputs

The workflow includes checks for:

- Row-count preservation during concatenation.
- Residential-only inputs where required.
- Duplicate monthly source versions in mortgage enrichment.
- Many-to-one mortgage-rate joins and complete rate matches.
- Numeric ranges, date ordering, and coordinate validity.
- Expected output types and retained missing values.
- Row-count preservation during school district matching.
- Dataset size and median changes after IQR filtering.

These checks support review and reproducibility; they do not establish complete MLS coverage or eliminate every source-data issue.

## Confidentiality

MLS records supplied through the internship are confidential business data and are excluded from version control.

Do not commit raw exports, processed transaction datasets, credentials, or internal program documents. Share dashboards, extracts, screenshots, and reports only when authorized and consistent with applicable data-use terms.

## Acknowledgments

Developed as part of the **IDX Exchange Data Analyst Internship**.

Additional data sources:

- [FRED / Freddie Mac mortgage-rate series](https://fred.stlouisfed.org/series/MORTGAGE30US)
- [California School District Areas, 2024–25](https://data.ca.gov/dataset/california-school-district-areas-2024-25/resource/7dfaf005-58eb-45db-93b1-7aff091b2172)