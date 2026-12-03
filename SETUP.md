# Setup & Run Instructions

STAT 486 Fall 2026 – Savanna & Jillian

## Repository layout

| Path | Contents |
|------|----------|
| `README.md`, `SETUP.md` | Project overview, checkpoint log, and setup instructions |
| `pyproject.toml`, `uv.lock`, `.python-version` | Dependencies, locked versions, and Python version |
| `dashboard.py`, `app.py`, `pages/` | Streamlit entry point, statement processing, and dashboard pages |
| `dashboard/` | Import, export and validation, analytics, search, budgets, and bank profiles |
| `ml/bank_statment_processor.py`, `ml/quality_checks.py` | Build cleaned CSVs and produce data-quality reports |
| `ml/ml_models.py`, `ml/person_labels.py`, `ml/first_result.py` | Model utilities and the earlier baseline and KNN experiment |
| `ml/model_comparison.py`, `ml/feature_ablation.py`, `ml/make_figures.py` | Tuned model comparison, feature experiments, and figures |
| `docs/` | Project plan, category guide, earlier report, and checkpoint write-ups |
| `results/` | Published results and data-quality reports, tables, and figures |
| `tests/` | Tests for data processing, quality checks, and experiments |
| `.data/` | Local private raw bank CSVs and duplicate reviews; not committed |

## 1. Prerequisites

* [uv](https://docs.astral.sh/uv/) (the project uses a `uv` environment)
* Python 3.13 (see `.python-version`)

## 2. Install the environment

```bash
uv sync --locked
```

Run commands from the repository root. This creates the project `.venv` using
`pyproject.toml` and the committed `uv.lock`; `--locked` checks that the lock
file is current. uv can install the Python version specified by `.python-version`.

## 3. Script pipeline (reproducible run)

The script pipeline cleans bank CSVs and saves a separate transaction file for
each person. It runs from the command line without opening the Streamlit app.
The repository also includes ML experiments for analyzing the labeled files.

### Prepare bank statements

Export transactions as CSV files from each bank. In the repository's `.data/`
folder, create a folder for each person and, inside it, a separate folder for
each bank they use. Put the bank's CSV exports directly in that bank folder;
use separate CSVs for different accounts or statement periods. For example:

```text
.data/
  savanna/
    sofi/
      checking.csv
      savings.csv
    goldenwest/
      credit card.csv
  jillian/
    bank of america/
      checking.csv
      credit card.csv
```

By default, Person A uses the folder `savanna` and Person B uses `jillian`.
To use different folder names, pass them to the processor as shown below;
you do not need to edit the code. The script reads CSVs directly inside each
bank folder, combines a person's files, and skips a person if their folder or
bank CSVs are missing. `.data/` is private and ignored by Git.

**Folder and file names matter.** The processor matches each bank folder name
to `goldenwest`, `sofi`, `capital one`, or `bank of america`; use these exact
folder names to avoid an unintended match. It infers the account from each
CSV's filename using `ACCOUNT_MAP`: `checking`, `savings`, `credit card` or
`cc`, `imm` (money market), and `gold` (gold account). Use a clear account
name such as `checking.csv` or `credit card.csv`. Multiple exports for the
same account can be placed in the same folder with distinct names, such as
`checking_2025.csv` and `checking_2026.csv`. Matching is approximate and
always selects a closest match, so inspect the printed bank matches and the
`bank` and `account` values in the output, especially for unfamiliar names.

**Supported layouts and changes.** The processor handles the current exports
for Goldenwest, SoFi, Capital One, and Bank of America; a bank may change its
export format. In `load_bank_file()` in
[`ml/bank_statment_processor.py`](ml/bank_statment_processor.py), Goldenwest
renames `posting date` and `type`, Capital One converts separate `debit` and
`credit` columns, Bank of America renames `transaction date`, and SoFi uses
the common column names. All layouts must produce a date, description, and
numeric amount; credit-card rows must have a debit/credit type after
conversion. Capital One creates that type from its separate debit and credit
columns; other credit-card layouts need a `type` or `category type` column. For another
bank or changed layout, add its name to `KNOWN_BANKS` and add or adjust the
corresponding conversion in `load_bank_file()` so those fields and signs are
correct. Add account keywords to `ACCOUNT_MAP` if needed. Review
`NOISE_PATTERNS` as well: matching descriptions are removed automatically.
Test the changes with representative exports and inspect the resulting dates,
amount signs, accounts, and rows before labeling. Alternatively, use the
Streamlit app's column-mapping flow for a new bank.

### Run the processor

```bash
# Build clean, UNLABELED datasets (one per person) from .data/
uv run python -m ml.bank_statment_processor
```

To use different people, create matching folders (for example, `.data/alex/`
and `.data/sam/`) and run:

```bash
uv run python -m ml.bank_statment_processor --person-a alex --person-b sam
```

This writes `alex_transactions.csv` and `sam_transactions.csv` in the project
root. Each name may contain letters, numbers, underscores, and hyphens; the two
names must differ.
Existing output files are overwritten.

**Privacy warning:** Custom output filenames are not automatically ignored by
Git. Add each private CSV path to `.gitignore` before creating or saving it;
for example, add `/alex_transactions.csv` and `/sam_transactions.csv` on
separate lines for files in the project root. Include any renamed labeled
copies too. Check with `git check-ignore -v alex_transactions.csv` and
`git status --short` before committing. Ignore rules do not protect files
already tracked by Git. To run quality checks for a custom person, for example, use
`uv run python -m ml.quality_checks alex`.

Outputs:

* `savanna_transactions.csv` and `jillian_transactions.csv` – columns:
  `date, description, type, amount, main_category,
  sub_category, bank, account`.
  The description is the original bank text; the processor keeps a separate
  internal duplicate-review key but does not export it.
* `main_category` / `sub_category` start **blank on purpose**. Fill them in by
  hand in a CSV editor or with the app, using the category guide.

### Cleaned CSV template

Both the bank statement processor and the Streamlit app produce a CSV with
one transaction per row and these headers in this exact order:

| date | description | type | amount | main_category | sub_category | bank | account |
|------|-------------|------|-------:|---------------|--------------|------|---------|
| 2025-01-15 | EXAMPLE GROCERY | debit | -25.50 | Food & Dining | Groceries | Example Bank | Checking |
| 2025-01-16 | EXAMPLE PAYROLL | credit | 1000.00 | | | Example Bank | Checking |

These are fictional examples. `date` is the transaction date, `description`
is the original bank text, `type` is debit or credit, and `amount` is signed
(negative for spending and positive for income). `bank` and `account` identify
the source. The two category fields can both be blank until labeling; fill
both using [the category guide](docs/CATEGORY_GUIDE.md) before model analysis.

To obtain this file, either run the processor above, which writes the CSVs
locally in the project root, or use **Process statements** in the Streamlit
app to upload and review your exports, then select **Download transactions**
to save the cleaned CSV. The app can also label the rows before download.
Keep these files private.

## 4. Streamlit app (interactive labeling)

The Streamlit dashboard is an interactive alternative for importing and labeling
transactions. Its CSV download uses the same fields as the processor output.
Uploaded data stays in the current Streamlit session, so download your work to
keep a copy.

```bash
uv run streamlit run dashboard.py
```

Pages:

* **Home** – overview of the workflow.
* **Process statements** – upload bank CSVs, pick bank/column mapping, review
  rows, optionally assign category pairs, and download the CSV. Categories are
  never auto-filled; rows may remain uncategorized, or you can label them in
  the review panel. To continue in a later session, upload the prior website
  CSV download and choose **Load previous download and resume labeling**.
* **Overview / Analytics** – charts of income, spending, and category totals.
* **Budget** – monthly budget planning.

## 5. ML workflow (our project question)

Label transactions in the app or CSV and save each person's file separately.
The current comparison runs both
within-person and cross-person experiments on the two labeled files. For custom
people, pass their labeled files using `--person-a` and `--person-b` (the old
`--savanna` and `--jillian` options still work). Person labels in the output
come from the CSV filenames: `alex_transactions_labeled.csv` becomes `Alex`.
The suffixes `_transactions`, `_labeled`, and `_transactions_labeled` are
removed; underscores in the remaining name become spaces. Use different
filenames that produce different labels. The generated labels appear in output
tables and figures, so avoid sensitive filenames if those outputs will be shared.

For the default filenames:

```bash
uv run python -m ml.model_comparison --jillian jillian_transactions_labeled.csv --savanna savanna_transactions.csv --output results/new_tuned_comparison
uv run python -m ml.feature_ablation --jillian jillian_transactions_labeled.csv --savanna savanna_transactions.csv --output results/tables/new_ablation_scores.csv
```

For example, after labeling the custom files as
`alex_transactions_labeled.csv` and `sam_transactions_labeled.csv`, run:

```bash
uv run python -m ml.model_comparison --person-a alex_transactions_labeled.csv --person-b sam_transactions_labeled.csv --output results/new_tuned_comparison
uv run python -m ml.feature_ablation --person-a alex_transactions_labeled.csv --person-b sam_transactions_labeled.csv --output results/tables/new_ablation_scores.csv
```

The comparison command uses the `--output` name as a base for three CSV files
in a `tables/` subfolder of its output directory: `*_scores.csv`,
`*_selections.csv`, and `*_cross_person.csv`; it does not write a Markdown
report. For the commands above, both tuned-comparison and feature-ablation
tables are saved in `results/tables/`. Report
graphics are in `results/media/`; the workflow-graphic writer defaults to that
folder. Choose new output names to preserve earlier results. The feature-ablation
runner saves aggregate scores as it progresses; use `--resume` only when the
input data and experiment settings have not changed. Both commands keep the
source CSVs private. The embedding models require the pretrained
`all-MiniLM-L6-v2` model to be downloaded on first use or already cached.
The original `ml.first_result` runner remains available for the earlier checkpoint.
See [the final results](results/final_results_nov19.md) for published results and limitations.
The original labeled data is private, so new data will produce different scores.

To recreate the published figures from the committed tables, run
`uv run python -m ml.make_figures`. This overwrites the corresponding SVGs in
`results/media/`; use the script's `--scores`, `--ablation`, and `--media`
options to use different tables or an alternate output folder. For example,
after running the two experiments with custom files and the output names above:

```bash
uv run python -m ml.make_figures --scores results/tables/new_tuned_comparison_scores.csv --ablation results/tables/new_ablation_scores.csv --media results/new_media
```

The figures take their person labels from the two tables, which must describe
the same people.

## 6. Using your own bank exports (data instructions)

* Put each person's exports under `.data/<person>/<bank>/` (for example,
  `.data/savanna/sofi/sofi_checking.csv`). The default person folders are
  `savanna` and `jillian`; use the processor flags above for other names.
* The processor matches bank folder names to Goldenwest, SoFi, Capital One,
  or Bank of America and infers the account from the filename. Check its
  printed matches. For other bank layouts, use the app's column-mapping UI.
* **Privacy:** raw statements and the labeled dataset are private per our plan —
  do not commit `.data/` or labeled CSVs. To reproduce, run the pipeline on
  your own bank exports.

### Safe private-data workflow

1. Copy the bank exports into the correct private folders. Do not put them in
   `docs/`, `ml/`, `results/`, or the repository root:

   ```text
   .data\
     savanna\
       sofi\sofi_checking.csv
       goldenwest\credit card.csv
     jillian\
       bank of america\boa_credit_card.csv
   ```

2. From the repository root, build the two standardized, unlabeled files:

   ```powershell
   uv run python -m ml.bank_statment_processor
   ```

   This writes `savanna_transactions.csv` and `jillian_transactions.csv` for
   the people with input files. Existing files with those names are overwritten,
   so move labeled copies to a safe private location first. Review possible
   duplicates in `.data/<person>/duplicates_review.csv`: enter `keep` or
   `remove` and rerun the processor. Blank decisions keep all copies. Label
   `main_category` and `sub_category` in the app or a CSV editor and save the
   labeled copies privately. The default filenames used below are
   `savanna_transactions.csv` and `jillian_transactions_labeled.csv`.

3. Before running the experiments, confirm that both labeled files exist and
   contain the columns shown in the cleaned CSV template. Use the filenames
   above or substitute your own paths in the experiment commands.

4. Run the tuned comparison and feature ablation using the commands in
   [ML workflow](#5-ml-workflow-our-project-question). Choose output names
   that do not overwrite published results. To reproduce the earlier checkpoint
   instead, specify a new output file:

   ```bash
   uv run python -m ml.first_result --jillian jillian_transactions_labeled.csv --savanna savanna_transactions.csv --output results/new_first_result.md
   ```

5. Before committing documentation or code, verify that private files are
   ignored:

   ```powershell
   git check-ignore -v ".data\savanna\sofi\sofi_checking.csv" `
     ".data\jillian\bank of america\boa_credit_card.csv" `
     "jillian_transactions_labeled.csv" `
     "savanna_transactions.csv"
   git status --short
   ```

   `git check-ignore` should print an ignore rule for each path. The private
   files should not appear in `git status --short`. Only the listed filenames
   and paths are covered by these rules; check any other private output path
   before committing. Do not use `git add -f` on
   private files. If one appears in `git status`, stop and remove it from the
   staging area before committing.

## 7. Tests

```bash
uv run python -m unittest discover -s tests -v
```

Run after any change that touches importing, onboarding, or export logic.

## 8. Common issues

* `streamlit` not found → run `uv sync` first.
* App rejects a download → one or more rows have missing required transaction
  fields, an invalid date or amount, or only half of a category pair. Categories
  may be left blank, but Main Category and Sub Category must be filled together.
* New bank CSV won't parse → use the app's "Other / new bank" flow and map the
  columns. The processor only supports the bank layouts listed above.
