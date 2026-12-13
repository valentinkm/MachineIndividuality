#!/usr/bin/env python3
"""
postprocess_pipeline.py — Data Postprocessing (Pipeline Step 0)

Merges and cleans raw model norm CSVs into analysis-ready datasets.

Operations:
  1. Merge per-model raw CSV files (handles sharded, full-run, and offline formats)
  2. Extract the rating of every row from its response text (rating_extraction.py)
     and validate it against the norm-specific scale (resources/norm_scales.csv)
  3. Combine bipolar valence (positive - negative) into a single valence_mohammad score
  4. Flag outliers (out-of-scale ratings), compute is_effective_valid and give
     every row without a valid rating its reason (invalid_reason)
  5. Cap stochastic repetitions at 5 valid ratings per (model, norm, word)
  6. Split into stochastic/ (T=1.0) and deterministic/ (T=0) subdirectories

Inputs:  outputs/raw_behavior/model_norms/*.csv
Outputs: outputs/raw_behavior/model_norms_clean/{stochastic,deterministic}/*.csv
Report:  outputs/postprocessing_report.txt, outputs/postprocessing_invalid_reasons.csv

Columns of the cleaned files (OUTPUT_COLUMNS):
  model_key ... temperature   the fields of the raw row as the generation code
                              stored them.  cleaned_rating is the number that
                              was parsed at generation time; it is not used.
                              endpoint_url is written empty.
  attempt_type                zero_shot or the retry stage of the row
  num_count, is_verbose       number of numbers in raw_response, and whether > 1
  rating_val                  the rating: the number the response states
                              (for valence_mohammad: positive minus negative)
  is_outlier                  rating_val is not on the scale of the norm
  is_effective_valid          the row has a rating on the scale
  invalid_reason              empty for valid rows, otherwise one of INVALID_REASONS
  model                       model name (from the file name)

Usage:
    python src/analysis/postprocess_pipeline.py
"""

import pandas as pd
import glob
import os
import re
import sys
import csv as csv_mod
from collections import defaultdict
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rating_extraction import extract_rating, REASONS, FINAL_MARKER  # noqa: E402

# --- Configuration ---
RAW_DATA_DIR = "outputs/raw_behavior/model_norms"
CLEAN_DATA_DIR = "outputs/raw_behavior/model_norms_clean"
RESOURCE_DIR = "resources"
VOCAB_FILE = os.path.join(RESOURCE_DIR, "psychNorms_vocab.csv")
SCALE_FILE = os.path.join(RESOURCE_DIR, "norm_scales.csv")
REPORT_FILE = "outputs/postprocessing_report.txt"
REASONS_FILE = "outputs/postprocessing_invalid_reasons.csv"

# Why a row has no valid rating: the reasons of extract_rating, and a rating
# that is not on the scale of its norm
INVALID_REASONS = REASONS + ('out_of_scale',)

# Columns of every cleaned file, in this order
OUTPUT_COLUMNS = [
    'model_key', 'backend', 'endpoint_url', 'norm', 'word', 'raw_response',
    'cleaned_text', 'cleaned_rating', 'temperature', 'attempt_type',
    'num_count', 'is_verbose', 'rating_val', 'is_outlier', 'is_effective_valid',
    'invalid_reason', 'model',
]

# Regex for parsing filenames - multiple patterns for different source types
# Pattern 1: Sharded batched files (legacy API runs)
# Examples: falcon_h1_34b_it_vllm_batched_hitemp_shard0of1.csv
SHARD_PATTERN = re.compile(r"(.+?)_(?:vllm|hf|mock)_batched(_hitemp)?_shard(\d+)of(\d+)\.csv")

# Pattern 2: Non-sharded batched files (legacy API runs)
# Examples: falcon_h1_34b_it_vllm_batched.csv, falcon_h1_34b_it_vllm_batched_hitemp.csv
BATCHED_PATTERN = re.compile(r"(.+?)_(?:vllm|hf|mock)_batched(_hitemp)?\.csv")

# Pattern 3: DAIS offline runs
# Examples: falcon_h1_34b_it_offline_temp0.0.csv, phi_4_offline_temp1.0.csv
OFFLINE_PATTERN = re.compile(r"(.+?)_offline_temp(\d+\.\d+)\.csv")

# Attempt type mapping: offline files store the attempt as a code 0-4, batched files as a label
ATTEMPT_CODE_MAP = {
    '0': 'zero_shot', '1': 'retry_s1_scale', '2': 'retry_s2_parse',
    '3': 'retry_s3_temp', '4': 'retry_s4_refusal',
}
ATTEMPT_CODE_MAP_FLOAT = {float(k): v for k, v in ATTEMPT_CODE_MAP.items()}
ATTEMPT_LABELS = set(ATTEMPT_CODE_MAP.values())

# --- Raw row layouts ---
# The generation code changed the number of columns it writes twice, and it
# appends to existing files without rewriting their header.  A raw file can
# therefore hold rows of several layouts under one header.  The first eight
# fields are the same in every layout:
#   model_key, backend, endpoint_url, norm, word, raw_response, cleaned_text, cleaned_rating
# The layouts differ in the fields that follow (the "tail"):
#   T9    temperature                       (9 fields)
#   T10c  temperature, attempt code 0-4     (10 fields)
#   T10l  temperature, attempt label        (10 fields)
#   T11   temperature, attempt code, label  (11 fields)
# These are all layouts that occur in the raw files of the paper (inventory of
# all rows, December 2026).  A field is written with csv quoting, so a comma
# inside a response does not add fields; no row with additional fields occurs.
BASE_HEADER = ['model_key', 'backend', 'endpoint_url', 'norm', 'word',
               'raw_response', 'cleaned_text', 'cleaned_rating', 'temperature']
# Layouts allowed under each header, by the header's last column
EXPECTED_LAYOUTS = {
    'temperature':   ('T9', 'T10c', 'T11'),   # 9-column header (offline files)
    'retry_attempt': ('T10c', 'T11'),         # 10-column header (offline files)
    'attempt_type':  ('T10l',),               # 10-column header (endpoint files)
}
TEMPERATURE_RE = re.compile(r'^\d+\.\d+$')
UNRECOGNISED_ROWS_FILE = "outputs/postprocessing_unrecognised_rows.csv"
# Rows that fit no known layout, collected over all files of a run
UNRECOGNISED_ROWS = []


def classify_raw_row(row):
    """
    Name the layout of one raw row (a list of fields as returned by csv.reader).

    Returns one of 'T9', 'T10c', 'T10l', 'T11', or None if the row fits none
    of them.  The decision uses the number of fields and the tail together:
    the temperature is always written with a decimal point (e.g. 1.0), the
    attempt code never is (0-4), and the label is one of five fixed strings,
    so the four layouts cannot be mistaken for one another.
    """
    n = len(row)
    if n == 11:
        if (row[10] in ATTEMPT_LABELS and row[9] in ATTEMPT_CODE_MAP
                and ATTEMPT_CODE_MAP[row[9]] == row[10]
                and TEMPERATURE_RE.match(row[8])):
            return 'T11'
    elif n == 10:
        if TEMPERATURE_RE.match(row[8]):
            if row[9] in ATTEMPT_CODE_MAP:
                return 'T10c'
            if row[9] in ATTEMPT_LABELS:
                return 'T10l'
    elif n == 9:
        if TEMPERATURE_RE.match(row[8]):
            return 'T9'
    return None


def scan_raw_layouts(filepath, header):
    """
    Read every row of a raw file with csv.reader and classify its layout.

    Returns (counts, long_rows, unrecognised):
      counts        {(n_fields, layout or None): number of rows}
      long_rows     rows of layout T11 under the 9-column header, mapped to
                    their columns.  pandas cannot read these together with
                    the 9- and 10-field rows of the same file (Pass 1 of
                    read_raw_csv_robust skips them), so they are returned here.
      unrecognised  rows that fit no layout allowed under this header, as
                    dicts with file, line, n_fields and the row text.
    Nothing is guessed: a row is either mapped by its layout or listed.
    """
    expected = EXPECTED_LAYOUTS.get(header[-1]) if header else None
    if expected is None or header[:len(BASE_HEADER)] != BASE_HEADER:
        raise ValueError(f"{filepath}: unknown header {header}")
    n_cols = len(header)
    counts = defaultdict(int)
    long_rows = []
    unrecognised = []
    with open(filepath) as f:
        reader = csv_mod.reader(f)
        next(reader)  # skip header
        line = reader.line_num
        for row in reader:
            first_line = line + 1
            line = reader.line_num
            layout = classify_raw_row(row)
            if layout not in expected:
                layout = None
            counts[(len(row), layout)] += 1
            if layout is None:
                unrecognised.append({
                    'file': os.path.basename(filepath), 'line': first_line,
                    'n_fields': len(row), 'row': csv_row_text(row),
                })
            elif layout == 'T11' and n_cols == 9:
                data = dict(zip(header, row[:9]))
                data['attempt_type'] = row[10]
                long_rows.append(data)
    return counts, long_rows, unrecognised


def csv_row_text(row, max_len=2000):
    """One raw row as a single line of text for the list of unrecognised rows."""
    text = ' | '.join(row).replace('\n', '\\n')
    return text if len(text) <= max_len else text[:max_len] + f' ...[{len(text)} characters]'


def read_raw_csv_robust(filepath):
    """
    Read a raw CSV file whose rows can have several layouts (see "Raw row
    layouts" above) and return one row per raw row with the columns of
    BASE_HEADER plus attempt_type.  In every layout attempt_type is the label
    of the row's attempt: the label itself where the row has one, the label of
    its attempt code otherwise, and 'zero_shot' for rows without either (T9).

    Endpoint files (header ends in attempt_type) have one layout, T10l, and
    are read with pd.read_csv.

    Offline files are read in two passes:
      Pass 1 — pd.read_csv with one column more than the header declares.
               Under the 9-column header this reads T9 and T10c rows, under
               the 10-column header T10c and T11 rows.
      Pass 2 — T11 rows under the 9-column header have two fields more than
               the header and are skipped by Pass 1.  They are taken from the
               csv.reader scan and appended after the Pass 1 rows.

    Every row is classified by scan_raw_layouts.  A row that fits no layout
    allowed under the file's header is not used: it is counted, printed and
    written to UNRECOGNISED_ROWS_FILE.  If such a row has few enough fields
    for pandas to have read it in Pass 1, the function raises instead,
    because the row cannot be told apart from good rows afterwards.
    """
    # Read header to determine schema
    with open(filepath) as f:
        reader = csv_mod.reader(f)
        header = next(reader)

    counts, long_rows, unrecognised = scan_raw_layouts(filepath, header)
    n_rows = sum(counts.values())
    if unrecognised:
        UNRECOGNISED_ROWS.extend(unrecognised)
        print(f"    WARNING: {len(unrecognised):,} rows fit no known layout and are not used"
              f" (first at line {unrecognised[0]['line']:,}); see {UNRECOGNISED_ROWS_FILE}")

    # If attempt_type is already in the header (batched/API files), read normally
    if 'attempt_type' in header:
        if unrecognised:
            raise ValueError(
                f"{filepath}: {len(unrecognised):,} rows do not have the layout of the header"
                f" (first at line {unrecognised[0]['line']:,})")
        df = pd.read_csv(filepath, low_memory=False)
        if len(df) != n_rows:
            raise ValueError(f"{filepath}: pandas read {len(df):,} rows, csv.reader {n_rows:,}")
        return df

    n_cols = len(header)  # 9, or 10 with retry_attempt

    # --- Pass 1: pandas with one more column than the header ---
    extended_header = header + ['_attempt_code']
    df = pd.read_csv(
        filepath,
        names=extended_header,
        header=None,        # we supply our own names
        skiprows=1,         # skip the original header row
        on_bad_lines='skip',
        low_memory=False,
    )
    n_pass1 = len(df)

    # Pass 1 must have read exactly the rows with at most n_cols + 1 fields,
    # and all of them must have a known layout
    n_short = sum(c for (n, _), c in counts.items() if n <= n_cols + 1)
    n_short_unrecognised = sum(c for (n, lay), c in counts.items() if n <= n_cols + 1 and lay is None)
    if n_pass1 != n_short:
        raise ValueError(f"{filepath}: pandas read {n_pass1:,} rows in Pass 1,"
                         f" csv.reader finds {n_short:,} rows with at most {n_cols + 1} fields")
    if n_short_unrecognised:
        raise ValueError(f"{filepath}: {n_short_unrecognised:,} rows with at most {n_cols + 1} fields"
                         f" fit no known layout; they cannot be separated from the rows read in Pass 1")

    # The attempt code is the tenth field: the extra column under the 9-column
    # header (missing in T9 rows → zero_shot), retry_attempt under the other
    code_column = 'retry_attempt' if 'retry_attempt' in header else '_attempt_code'
    df['attempt_type'] = pd.to_numeric(df[code_column]).map(ATTEMPT_CODE_MAP_FLOAT).fillna('zero_shot')
    df = df[BASE_HEADER + ['attempt_type']]

    # --- Pass 2: append the T11 rows of 9-column-header files ---
    n_long = len(long_rows)
    if long_rows:
        df = pd.concat([df, pd.DataFrame(long_rows)], ignore_index=True)

    n_unused = n_rows - n_pass1 - n_long
    if n_unused != len(unrecognised):
        raise ValueError(f"{filepath}: {n_rows:,} rows, {n_pass1:,} + {n_long:,} read,"
                         f" {len(unrecognised):,} listed as unrecognised")
    layout_text = ', '.join(f"{lay or 'unrecognised'}/{n} fields: {c:,}"
                            for (n, lay), c in sorted(counts.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))))
    print(f"    {os.path.basename(filepath)}: {n_pass1:,} rows in Pass 1 + {n_long:,} in Pass 2"
          f" = {len(df):,} of {n_rows:,} rows ({layout_text})")
    return df


def assert_numeric_temperature(df, label):
    """
    Fail if any cleaned row has a temperature that is not a number.

    The temperature is the last field that all raw layouts share.  A text
    value or a missing value in it means that the columns of the row are
    shifted, i.e. the raw row was read with the wrong layout, and that its
    rating is not the model's answer.
    """
    temperature = pd.to_numeric(df['temperature'], errors='coerce')
    bad = df[temperature.isna()]
    if len(bad):
        examples = bad['temperature'].astype(str).value_counts().head(5).to_dict()
        raise AssertionError(
            f"{label}: {len(bad):,} of {len(df):,} cleaned rows have a non-numeric temperature"
            f" (most frequent values: {examples}). The columns of these rows are shifted.")


def write_unrecognised_rows(path=None):
    """Write the raw rows that fit no known layout (possibly none) to a CSV file."""
    path = path or UNRECOGNISED_ROWS_FILE
    pd.DataFrame(UNRECOGNISED_ROWS, columns=['file', 'line', 'n_fields', 'row']).to_csv(path, index=False)
    return len(UNRECOGNISED_ROWS)


def load_norm_scales():
    """Load validation scales."""
    scales = {}
    if not os.path.exists(SCALE_FILE):
        print(f"Warning: {SCALE_FILE} not found.")
        return scales
    
    try:
        df = pd.read_csv(SCALE_FILE)
        for _, row in df.iterrows():
            norm = row['norm']
            rule = {
                'min': float(row['min_value']) if pd.notna(row['min_value']) else None,
                'max': float(row['max_value']) if pd.notna(row['max_value']) else None,
                'type': row['scale_type'],
                'valid_values': None
            }
            if rule['type'] == 'discrete' and pd.notna(row['valid_values']):
                try:
                    vals = {float(v.strip()) for v in str(row['valid_values']).split(',')}
                    rule['valid_values'] = vals
                except:
                    pass
            scales[norm] = rule
    except Exception as e:
        print(f"Error loading scales: {e}")
    return scales

# Order in which the raw files of one model and condition are concatenated.
# The order matters: the cap keeps the first valid ratings per word in this
# order (five for stochastic, one for deterministic files), and it sets the
# row and column order of the cleaned files.  glob returns directory order,
# which differs between machines; this list is the order in which the
# published cleaned files were built.  A file that is not listed is read after
# the listed files of its group, in alphabetical order.
RAW_FILE_ORDER = [
    # deterministic
    'falcon_h1_34b_it_offline_temp0.0.csv', 'falcon_h1_34b_it_vllm_batched.csv',
    'gemma27b_vllm_batched.csv',
    'gptoss_120b_vllm_batched.csv', 'gptoss_120b_offline_temp0.0.csv',
    'gptoss_20b_vllm_batched.csv', 'gptoss_20b_offline_temp0.0.csv',
    'granite_4_small_offline_temp0.0.csv', 'granite_4_small_vllm_batched.csv',
    'mistral24b_offline_temp0.0.csv', 'mistral24b_vllm_batched.csv',
    'olmo3_32b_it_offline_temp0.0.csv', 'olmo3_32b_it_vllm_batched.csv',
    'phi_4_offline_temp0.0.csv', 'phi_4_vllm_batched.csv',
    'qwen32b_offline_temp0.0.csv', 'qwen32b_vllm_batched.csv',
    'qwen3_235b_it_offline_temp0.0.csv', 'qwen3_235b_it_vllm_batched.csv',
    # stochastic
    'falcon_h1_34b_it_vllm_batched_hitemp_shard0of1.csv', 'falcon_h1_34b_it_offline_temp1.0.csv',
    'falcon_h1_34b_it_vllm_batched_hitemp.csv',
    'gemma27b_vllm_batched_hitemp.csv',
    'gptoss_120b_vllm_batched_hitemp.csv', 'gptoss_120b_offline_temp1.0.csv',
    'gptoss_20b_offline_temp1.0.csv', 'gptoss_20b_vllm_batched_hitemp.csv',
    'granite_4_small_vllm_batched_hitemp.csv', 'granite_4_small_offline_temp1.0.csv',
    'mistral24b_vllm_batched_hitemp.csv', 'mistral24b_offline_temp1.0.csv',
    'olmo3_32b_it_offline_temp1.0.csv', 'olmo3_32b_it_vllm_batched_hitemp.csv',
    'phi_4_offline_temp1.0.csv', 'phi_4_vllm_batched_hitemp.csv',
    'qwen32b_vllm_batched_hitemp.csv', 'qwen32b_offline_temp1.0.csv',
    'qwen3_235b_it_vllm_batched_hitemp.csv', 'qwen3_235b_it_offline_temp1.0.csv',
]


def raw_file_sort_key(path):
    """Sort key that puts raw files in RAW_FILE_ORDER, unlisted files after them by name."""
    name = os.path.basename(path)
    if name in RAW_FILE_ORDER:
        return (0, RAW_FILE_ORDER.index(name), name)
    return (1, 0, name)


def get_file_groups(directory):
    """
    Scans directory and groups files by (Model, Condition).
    Condition: 'stochastic' (hitemp/temp>0) or 'deterministic' (std/temp=0).
    Handles multiple file formats: sharded, batched, and offline.
    The files of a group are listed in RAW_FILE_ORDER.
    """
    groups = defaultdict(list)
    files = sorted(glob.glob(os.path.join(directory, "*.csv")), key=raw_file_sort_key)
    
    print(f"Scanning {len(files)} files in {directory}...")
    
    for f in files:
        fname = os.path.basename(f)
        matched = False
        
        # Try Pattern 1: Sharded files
        match = SHARD_PATTERN.match(fname)
        if match:
            raw_model = match.group(1).strip('_')
            is_hitemp = bool(match.group(2))
            condition = "stochastic" if is_hitemp else "deterministic"
            groups[(raw_model, condition)].append(f)
            matched = True
        
        # Try Pattern 2: Non-sharded batched files
        if not matched:
            match = BATCHED_PATTERN.match(fname)
            if match:
                raw_model = match.group(1).strip('_')
                is_hitemp = bool(match.group(2))
                condition = "stochastic" if is_hitemp else "deterministic"
                groups[(raw_model, condition)].append(f)
                matched = True
        
        # Try Pattern 3: DAIS offline files
        if not matched:
            match = OFFLINE_PATTERN.match(fname)
            if match:
                raw_model = match.group(1).strip('_')
                temp = float(match.group(2))
                condition = "stochastic" if temp > 0 else "deterministic"
                groups[(raw_model, condition)].append(f)
                matched = True
        
        # Skip test files, manifests, and already-merged files
        if not matched:
            if not any(x in fname for x in ["test_", "manifest", "merged", "missing"]):
                print(f"Skipping unmatched file: {fname}")
    
    return groups


def count_numbers_in_response(text):
    """Counts how many distinct numbers are in the raw response."""
    if not isinstance(text, str):
        return 0
    # Find all integer or decimal numbers
    # Avoid counting inside words, but usually LLM output is separated.
    # Simple regex for numbers
    nums = re.findall(r'-?\d*\.?\d+', text)
    # Filter out common formatting artifacts if strictness is needed, but broad is safer for detection
    # We only care if > 1 to detect verbose ranting that includes multiple ratings
    return len(nums)

def analyze_and_clean_group(model, condition, file_paths, scales, vocab_list):
    """
    Process one group: Merge -> Clean -> Metric Calc -> Deduplicate -> Save.
    """
    vocab_size = len(vocab_list)
    print(f"\n--- Processing {model} [{condition}] ({len(file_paths)} files) ---")
    
    # A file that cannot be read stops the run: skipping it would silently
    # remove its ratings from the cleaned data.
    dfs = []
    for f in file_paths:
        dfs.append(read_raw_csv_robust(f))

    if not dfs:
        return None

    full_df = pd.concat(dfs, ignore_index=True)
    total_raw_rows = len(full_df)
    
    # 1. Basic Column Checks
    if 'norm' not in full_df.columns or 'word' not in full_df.columns:
        print("Missing 'norm' or 'word' columns.")
        return None

    # 2. Quality & Error Analysis
    
    # Verbose Check (Raw response has multiple numbers?)
    if 'raw_response' in full_df.columns:
        full_df['num_count'] = full_df['raw_response'].astype(str).apply(count_numbers_in_response)
        full_df['is_verbose'] = full_df['num_count'] > 1
    else:
        full_df['is_verbose'] = False

    # Rating: the number each response states, or the reason why it states none.
    # A response text is parsed once, however many rows hold it.
    extracted = {raw: extract_rating(raw) for raw in full_df['raw_response'].dropna().unique()}
    no_response = extract_rating(None)
    ratings = [extracted.get(raw, no_response) for raw in full_df['raw_response']]
    full_df['rating_val'] = pd.Series([rating for rating, _ in ratings], index=full_df.index, dtype='float64')
    full_df['invalid_reason'] = [reason for _, reason in ratings]
    valid_numeric_mask = full_df['rating_val'].notna()
    extracted_rows = valid_numeric_mask.sum()
    # Rows without a rating, by norm and reason (the valence poles are counted here,
    # before they are combined)
    reason_counts = full_df[~valid_numeric_mask].groupby(['norm', 'invalid_reason']).size()

    # Combine bipolar valence: valence_mohammad = positive - negative
    # Both poles were collected as 0-3 unipolar ratings; their difference yields
    # a -3…+3 bipolar valence norm that maps to valence_mohammad in psychNorms.csv.
    pos_mask = (full_df['norm'] == 'valence_mohammad_positive') & valid_numeric_mask
    neg_mask = (full_df['norm'] == 'valence_mohammad_negative') & valid_numeric_mask

    if pos_mask.any() and neg_mask.any():
        pos_df = full_df[pos_mask].copy()
        neg_df = full_df[neg_mask].copy()
        pos_df['__rep'] = pos_df.groupby('word').cumcount()
        neg_df['__rep'] = neg_df.groupby('word').cumcount()
        merged = pos_df[['word', '__rep', 'rating_val']].merge(
            neg_df[['word', '__rep', 'rating_val']],
            on=['word', '__rep'], suffixes=('_pos', '_neg')
        )
        merged['bipolar_val'] = merged['rating_val_pos'] - merged['rating_val_neg']
        bipolar_df = pos_df.merge(
            merged[['word', '__rep', 'bipolar_val']], on=['word', '__rep']
        ).drop(columns=['__rep'])
        bipolar_df['norm'] = 'valence_mohammad'
        bipolar_df['rating_val'] = bipolar_df['bipolar_val']
        bipolar_df = bipolar_df.drop(columns=['bipolar_val'])
        # Remove ALL rows with positive/negative pole norms (including those without a rating)
        all_pos_mask = (full_df['norm'] == 'valence_mohammad_positive')
        all_neg_mask = (full_df['norm'] == 'valence_mohammad_negative')
        full_df = pd.concat(
            [full_df[~all_pos_mask & ~all_neg_mask], bipolar_df], ignore_index=True
        )
        valid_numeric_mask = full_df['rating_val'].notna()
        print(f"  Combined valence: {len(bipolar_df)} bipolar rows → norm='valence_mohammad'")
    else:
        if pos_mask.any() or neg_mask.any():
            print("  Warning: only one valence_mohammad pole present; skipping combination.")

    # Outlier Check
    full_df['is_outlier'] = False
    
    def check_outlier(row):
        norm = row['norm']
        val = row['rating_val']
        if pd.isna(val) or norm not in scales:
            return False
        
        rule = scales[norm]
        if rule['min'] is not None and val < rule['min']: return True
        if rule['max'] is not None and val > rule['max']: return True
        if rule['type'] == 'discrete' and rule['valid_values']:
            if val not in rule['valid_values']: return True
        return False

    if scales:
        full_df['is_outlier'] = full_df.apply(check_outlier, axis=1)
    full_df.loc[full_df['is_outlier'], 'invalid_reason'] = 'out_of_scale'

    # Rows by norm and reason, before the cap ('valid': a rating on the scale)
    reason_counts = pd.concat([
        reason_counts,
        full_df[valid_numeric_mask].groupby(['norm', 'invalid_reason']).size().rename(index={'': 'valid'}, level='invalid_reason'),
    ]).sort_index()

    # 3. Aggregating Pre-Deduplication Stats
    stats = {
        'model': model,
        'condition': condition,
        'files': len(file_paths),
        'raw_rows': total_raw_rows,
        'verbose_responses': full_df['is_verbose'].sum(),
        'parse_errors': total_raw_rows - extracted_rows,
        'valid_numeric': valid_numeric_mask.sum(),
        'outliers': full_df['is_outlier'].sum(),
        'error_distribution': reason_counts.groupby(level='invalid_reason').sum().drop('valid', errors='ignore').to_dict(),
        'reason_counts': reason_counts,
    }

    # 4. Selection Logic
    
    # Rows without a response and without a rating are not kept
    raw_response_missing = full_df['raw_response'].isna() | (full_df['raw_response'].astype(str).str.strip() == '')
    garbage_mask = raw_response_missing & ~valid_numeric_mask

    # Filter
    final_df = full_df[~garbage_mask].copy()

    # 0 = rating on the scale, 1 = rating not on the scale, 2 = no rating
    qual_scores = pd.Series(2, index=final_df.index)
    final_valid = final_df['rating_val'].notna()
    final_outlier = final_df['is_outlier']
    qual_scores[final_valid & final_outlier] = 1
    qual_scores[final_valid & ~final_outlier] = 0
    final_df['__quality_score'] = qual_scores

    # 5. Post-Deduplication Metrics & Completeness Checks
    norm_metrics = {}
    missing_items = []

    # A row is effectively valid if it has a rating on the scale of its norm
    final_df['is_effective_valid'] = (final_df['__quality_score'] == 0)
    target_reps = 1 if condition == 'deterministic' else 5

    # --- CAP to target_reps valid rows per (word, norm) ---
    # Keep first N effectively valid rows per (word, norm) in file order
    # File order favors zero-shot/canonical responses over recovery attempts
    valid_subset = final_df[final_df['is_effective_valid']].copy()
    invalid_subset = final_df[~final_df['is_effective_valid']].copy()

    pre_cap_valid = len(valid_subset)
    valid_subset = valid_subset.groupby(['norm', 'word']).head(target_reps)
    post_cap_valid = len(valid_subset)
    dropped_excess = pre_cap_valid - post_cap_valid

    final_df = pd.concat([valid_subset, invalid_subset], ignore_index=True)
    print(f"  Capped to {target_reps} valid reps/word: "
          f"{post_cap_valid:,} valid ({dropped_excess:,} excess dropped) + "
          f"{len(invalid_subset):,} invalid = {len(final_df):,} total")

    # Pre-calculate counts of effectively valid items per (norm, word)
    valid_counts_series = final_df[final_df['is_effective_valid']].groupby(['norm', 'word']).size()

    for norm, group in final_df.groupby('norm'):
        unique_cues = group['word'].nunique()
        total_rows = len(group)
        
        valid_count = group['rating_val'].notna().sum()
        outlier_count = group['is_outlier'].sum()
        error_count = (group['__quality_score'] == 2).sum()
        verbose_count = group['is_verbose'].sum()
        
        # Calculate Completeness for this Norm based on Target Vocab
        # How many words in VOCAB have >= target_reps valid responses?
        
        # Get counts for this norm specifically
        try:
            current_norm_counts = valid_counts_series.loc[norm]
        except KeyError:
            current_norm_counts = pd.Series(dtype=int)
            
        # Count how many words have >= target_reps
        satisfied_cues_count = (current_norm_counts >= target_reps).sum()
        
        completeness_pct = (satisfied_cues_count / vocab_size) if vocab_size else 0
        missing_cues_count = vocab_size - satisfied_cues_count
        
        norm_metrics[norm] = {
            'unique_cues_found': unique_cues,
            'satisfied_cues': satisfied_cues_count,
            'missing_cues': missing_cues_count,
            'completeness_pct': completeness_pct,
            'valid_rows': valid_count,
            'error_rows': error_count,
            'outlier_rows': outlier_count,
            'verbose_rows': verbose_count,
            'mean_rating': group['rating_val'].mean(),
            'std_rating': group['rating_val'].std()
        }
        
    # Full Missing Items Calculation
    # We Iterate over ALL norms in valid set (Keys from Scales + Keys from Data)
    all_norms = set(final_df['norm'].unique())
    if scales:
        all_norms.update(scales.keys())
        
    valid_norms_str = sorted([n for n in all_norms if isinstance(n, str) and n.strip()])
    
    print(f"Calculating missing items across {len(valid_norms_str)} norms x {vocab_size} words...")
    
    for norm in valid_norms_str:
        try:
            norm_series = valid_counts_series.loc[norm]
        except KeyError:
            norm_series = pd.Series(dtype=int)
            
        # We iterate vocab to find what's missing
        for word in vocab_list:
            cur_count = norm_series.get(word, 0)
            needed = target_reps - cur_count
            
            if needed > 0:
                missing_items.append({
                    "word": word,
                    "norm": norm,
                    "current_valid_reps": cur_count,
                    "target_reps": target_reps,
                    "needed_reps": needed
                })

    # 6. Save Cleaned Data
    # Add explicit model column for downstream analysis
    final_df['model'] = model
    
    # --- REDUCE FILE SIZE ---
    # A response in the channel format holds the reasoning before the answer.
    # Where it gave a rating, the text is replaced by a placeholder; it is kept
    # for rows without a rating.
    cleanable_mask = final_df['rating_val'].notna() & final_df['raw_response'].astype(str).str.contains(FINAL_MARKER, regex=False)
    if cleanable_mask.any():
        print(f"   -> Optimizing file size: Truncating verbose text for {cleanable_mask.sum()} valid rows...")
        final_df.loc[cleanable_mask, 'raw_response'] = "[VERBOSE_CLEANED]"

    # The address of the generation server is not part of the cleaned data
    final_df['endpoint_url'] = ''

    save_df = final_df[OUTPUT_COLUMNS]

    os.makedirs(os.path.join(CLEAN_DATA_DIR, condition), exist_ok=True)
    out_filename = f"{model}_{condition}.csv"
    out_path = os.path.join(CLEAN_DATA_DIR, condition, out_filename)
    
    assert_numeric_temperature(save_df, f"{model} [{condition}]")

    save_df.to_csv(out_path, index=False)
    print(f"Saved cleaned data to {out_path} ({len(save_df)} rows)")
    
    return stats, norm_metrics, missing_items

def main():
    print(f"Starting Psych Norms Postprocessing Pipeline at {datetime.datetime.now()}")
    
    # Load Resources
    scales = load_norm_scales()
    print(f"Loaded {len(scales)} norm scales.")
    
    try:
        vocab = pd.read_csv(VOCAB_FILE)
        vocab_list = vocab['word'].astype(str).tolist()
        vocab_size = len(vocab_list)
        print(f"Loaded vocab size: {vocab_size}")
    except:
        print("Warning: Could not load vocab file. Completeness percentages will be approximate.")
        vocab_list = []
        vocab_size = 0
        
    # Get Groups
    groups = get_file_groups(RAW_DATA_DIR)
    print(f"Found {len(groups)} Model-Condition pairs.")
    
    all_summaries = []
    reason_tables = []

    csv_report_file = REPORT_FILE.replace(".txt", ".csv")
    csv_cols = ['model', 'condition', 'norm', 
                'unique_cues_found', 'satisfied_cues', 'missing_cues', 'completeness_pct',
                'mean_rating', 'std_rating',
                'norm_valid_rows', 'norm_error_rows', 'norm_outlier_rows', 'norm_verbose_rows',
                'input_files', 'total_raw_rows', 'total_verbose_failures', 'total_parse_errors', 'total_outliers']
    
    # Initialize CSV header - overwrite existing to start fresh
    try:
        pd.DataFrame(columns=csv_cols).to_csv(csv_report_file, index=False)
        print(f"Initialized CSV summary file: {csv_report_file}")
    except Exception as e:
        print(f"Error initializing CSV file: {e}")
    
    with open(REPORT_FILE, 'w') as report:
        report.write("PSYCH NORMS POSTPROCESSING REPORT\n")
        report.write(f"Date: {datetime.datetime.now()}\n")
        report.write("==================================================\n\n")
        
        for (model, condition), file_paths in sorted(groups.items()):
            
            # Run Analysis
            res = analyze_and_clean_group(model, condition, file_paths, scales, vocab_list)
            if not res:
                report.write(f"Model: {model} | Condition: {condition} -> FAILED (No Data)\n\n")
                continue
                
            stats, norm_metrics, missing_items = res
            reason_table = stats['reason_counts'].rename('rows').reset_index()
            reason_table.insert(0, 'condition', condition)
            reason_table.insert(0, 'model', model)
            reason_tables.append(reason_table)

            # Collect data for CSV summary
            for norm, m in norm_metrics.items():
                row = {
                    'model': model,
                    'condition': condition,
                    'norm': norm,
                    'input_files': stats.get('files', 0),
                    'total_raw_rows': stats.get('raw_rows', 0),
                    'total_verbose_failures': stats.get('verbose_responses', 0),
                    'total_parse_errors': stats.get('parse_errors', 0),
                    'total_outliers': stats.get('outliers', 0),
                    'unique_cues_found': m['unique_cues_found'],
                    'satisfied_cues': m['satisfied_cues'],
                    'missing_cues': m['missing_cues'],
                    'completeness_pct': m['completeness_pct'],
                    'norm_valid_rows': m['valid_rows'],
                    'norm_error_rows': m['error_rows'],
                    'norm_outlier_rows': m['outlier_rows'],
                    'norm_verbose_rows': m['verbose_rows'],
                    'mean_rating': m['mean_rating'],
                    'std_rating': m['std_rating']
                }
                
                # Incrementally save to CSV
                try:
                    row_df = pd.DataFrame([row])
                    # Ensure alignment with header columns
                    final_cols = [c for c in csv_cols if c in row_df.columns]
                    # Write without header
                    row_df[final_cols].to_csv(csv_report_file, mode='a', header=False, index=False)
                except Exception as e:
                    print(f"Error appending to CSV: {e}")

                all_summaries.append(row)
            
            # Save Missing Items if any
            if missing_items:
                missing_df = pd.DataFrame(missing_items)
                
                missing_out_path = os.path.join(CLEAN_DATA_DIR, condition, f"missing_items_{model}_{condition}.csv")
                missing_df.to_csv(missing_out_path, index=False)
                print(f"   -> Generated MISSING ITEMS file: {missing_out_path} ({len(missing_df)} tasks)")
            else:
                 print(f"   -> No missing items for {model} {condition}! Complete.")
            
            # Write to Report
            report.write(f"Model: {model} | Condition: {condition}\n")
            report.write(f"  Input Files: {stats['files']}\n")
            report.write(f"  Raw Rows: {stats['raw_rows']:,}\n")
            report.write(f"  Raw Verbose Responses (>1 number): {stats['verbose_responses']:,}\n")
            report.write(f"  Raw Rows Without a Stated Answer: {stats['parse_errors']:,}\n")
            report.write(f"  Raw Outliers: {stats['outliers']:,}\n")

            if stats['error_distribution']:
                report.write("\n  --- Raw rows without a valid rating, by reason ---\n")
                for reason in INVALID_REASONS:
                    report.write(f"    {reason:<20} : {stats['error_distribution'].get(reason, 0):,}\n")
            
            report.write("\n  --- Norm Statistics (Cleaned Data & Completeness) ---\n")
            # Table Header
            # Columns: Norm (24), Found (6), Sat (6), Miss (6), %Cmp (6), Valid (7), Err (5), Outl (5), Verb (5), Mean (5)
            header = f"  {'Norm':<24} | {'Found':<6} | {'Sat':<6} | {'Miss':<6} | {'%Cmp':<6} | {'Valid':<7} | {'Err':<5} | {'Outl':<5} | {'Verb':<5} | {'Mean':<5}"
            report.write(f"{header}\n")
            report.write(f"  {'-'*len(header)}\n")
            
            for norm, m in sorted(norm_metrics.items()):
                # Format Percentage
                pct_str = f"{m['completeness_pct']:.1%}"
                report.write(f"  {norm:<24} | {m['unique_cues_found']:<6} | {m['satisfied_cues']:<6} | "
                             f"{m['missing_cues']:<6} | {pct_str:<6} | "
                             f"{m['valid_rows']:<7} | {m['error_rows']:<5} | {m['outlier_rows']:<5} | "
                             f"{m['verbose_rows']:<5} | {m['mean_rating']:<5.2f}\n")
            
            report.write("\n" + "="*50 + "\n\n")

    # Summary CSV already saved incrementally
    print(f"Summary statistics saved incrementally to {csv_report_file}")

    # Raw rows by model, condition, norm and reason ('valid' or one of INVALID_REASONS),
    # before the cap; the two valence poles are listed next to their combination
    if reason_tables:
        pd.concat(reason_tables, ignore_index=True).to_csv(REASONS_FILE, index=False)
        print(f"Rows by reason saved to {REASONS_FILE}")

    n_unrecognised = write_unrecognised_rows()
    print(f"Raw rows that fit no known layout (not used): {n_unrecognised:,}"
          f" (listed in {UNRECOGNISED_ROWS_FILE})")

    print(f"\nPipeline Complete. Report saved to {REPORT_FILE}")

if __name__ == "__main__":
    main()
