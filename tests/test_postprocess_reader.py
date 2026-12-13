#!/usr/bin/env python3
"""
Tests for step 0 (src/analysis/postprocess_pipeline.py): the raw-file reader
and the cleaned files.

Every row layout that occurs in the raw files is written to a synthetic file
and read back; each row must land in the right columns.  Rows that fit no
layout must be listed or stop the run, never be mapped by guessing.  Step 0
is then run on small raw files and the cleaned files are checked.

Run:  python tests/test_postprocess_reader.py      (or: pytest tests/)
"""
import csv
import importlib.util
import json
import os
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "postprocess_pipeline", os.path.join(ROOT, "src", "analysis", "postprocess_pipeline.py"))
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)

H9 = pp.BASE_HEADER
H10_RETRY = pp.BASE_HEADER + ['retry_attempt']
H10_LABEL = pp.BASE_HEADER + ['attempt_type']

REFUSAL = ('I\'m unable to provide a rating, as I cannot taste. On a scale from 0 to 5,\n'
           'you may want to rate "it" yourself.')


def prefix(norm, word, backend='offline_vllm'):
    return ['m', backend, 'OFFLINE_GPU', norm, word]


def t9(norm, word, raw, text, rating, temp='1.0'):
    return prefix(norm, word) + [raw, text, rating, temp]


def t10c(norm, word, raw, text, rating, temp='1.0', code='0'):
    backend = 'offline_vllm' if code == '0' else 'offline_retry'
    return prefix(norm, word, backend) + [raw, text, rating, temp, code]


def t10l(norm, word, raw, text, rating, temp='1.0', label='zero_shot'):
    return ['m', 'vllm', 'https://example.org/x', norm, word, raw, text, rating, temp, label]


def t11(norm, word, raw, text, rating, temp='1.0', code='0'):
    backend = 'offline_vllm' if code == '0' else 'offline_retry'
    return prefix(norm, word, backend) + [raw, text, rating, temp, code, pp.ATTEMPT_CODE_MAP[code]]


def write_raw(path, header, rows, quoting=csv.QUOTE_MINIMAL):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, quoting=quoting)
        w.writerow(header)
        w.writerows(rows)


def write_lines(path, lines):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        f.write('\r\n'.join(lines) + '\r\n')


def read(path):
    pp.UNRECOGNISED_ROWS.clear()
    df = pp.read_raw_csv_robust(path)
    return df, list(pp.UNRECOGNISED_ROWS)


def cell(df, word, col):
    rows = df[df['word'] == word]
    assert len(rows) == 1, f"{word}: {len(rows)} rows"
    return str(rows.iloc[0][col])


def test_classify_raw_row():
    assert pp.classify_raw_row(t9('n', 'w', '"3"', '3', '3')) == 'T9'
    assert pp.classify_raw_row(t10c('n', 'w', '"3"', '3', '3', code='4')) == 'T10c'
    assert pp.classify_raw_row(t10l('n', 'w', '"3"', '3', '3')) == 'T10l'
    assert pp.classify_raw_row(t11('n', 'w', '"3"', '3', '3', code='2')) == 'T11'
    # a rating that looks like a temperature or a code does not change the layout
    assert pp.classify_raw_row(t9('n', 'w', '"1.0"', '1.0', '1.0')) == 'T9'
    assert pp.classify_raw_row(t11('n', 'w', '"0"', '0', '0', code='0')) == 'T11'
    # not a layout: too few or too many fields, temperature missing, code and label disagree
    assert pp.classify_raw_row(t9('n', 'w', '"3"', '3', '3')[:8]) is None
    assert pp.classify_raw_row(t11('n', 'w', '"3"', '3', '3') + ['x']) is None
    assert pp.classify_raw_row(prefix('n', 'w') + ['a', 'b', '"3"', '3', '3', '1.0']) is None   # T9 plus one field
    assert pp.classify_raw_row(prefix('n', 'w') + ['"3"', '3', '3', '1.0', '2', 'zero_shot']) is None
    assert pp.classify_raw_row([]) is None


def test_nine_column_header_with_all_three_layouts(tmp):
    """Offline file with a 9-column header and rows of layout T9, T10c and T11 (e.g. phi_4_offline_temp1.0.csv)."""
    path = os.path.join(tmp, 'm_offline_temp1.0.csv')
    rows = [
        t9('haptic_lancaster', 'a9', '"3"', '3', '3'),
        t9('haptic_lancaster', 'b9', '"I say 2, clearly"', 'I say 2, clearly', '2'),
        t10c('haptic_lancaster', 'a10', '"4"', '4', '4', code='0'),
        t10c('haptic_lancaster', 'b10', '[RETRY_S3] "1"', '1', '1', temp='1.1', code='3'),
        t11('haptic_lancaster', 'a11', '"5"', '5', '5', code='0'),
        t11('haptic_lancaster', 'b11', '[RETRY_S4] "2"', '2', '2', code='4'),
        t11('gustatory_lancaster', 'c11', '"' + REFUSAL + '"', REFUSAL, 'NO_NUMBER_FOUND', code='0'),
        t11('gustatory_lancaster', 'd11', '[RETRY_S3] "0, I think"', '0, I think', '0', temp='1.1', code='3'),
    ]
    write_raw(path, H9, rows)
    df, unrecognised = read(path)
    assert unrecognised == []
    assert len(df) == len(rows)
    assert list(df.columns) == H9 + ['attempt_type']
    expected = {  # word: (raw_response, cleaned_text, cleaned_rating, temperature, attempt_type)
        'a9': ('"3"', '3', '3', '1.0', 'zero_shot'),
        'b9': ('"I say 2, clearly"', 'I say 2, clearly', '2', '1.0', 'zero_shot'),
        'a10': ('"4"', '4', '4', '1.0', 'zero_shot'),
        'b10': ('[RETRY_S3] "1"', '1', '1', '1.1', 'retry_s3_temp'),
        'a11': ('"5"', '5', '5', '1.0', 'zero_shot'),
        'b11': ('[RETRY_S4] "2"', '2', '2', '1.0', 'retry_s4_refusal'),
        'c11': ('"' + REFUSAL + '"', REFUSAL, 'NO_NUMBER_FOUND', '1.0', 'zero_shot'),
        'd11': ('[RETRY_S3] "0, I think"', '0, I think', '0', '1.1', 'retry_s3_temp'),
    }
    for word, values in expected.items():
        for col, value in zip(['raw_response', 'cleaned_text', 'cleaned_rating', 'temperature', 'attempt_type'], values):
            assert cell(df, word, col) == value, (word, col, cell(df, word, col), value)
    assert pd.to_numeric(df['temperature'], errors='coerce').notna().all()


def test_ten_column_header_retry_attempt(tmp):
    """Offline file with the 10-column header ending in retry_attempt and rows of layout T10c and T11."""
    path = os.path.join(tmp, 'm_offline_temp0.0.csv')
    rows = [
        t10c('aoa_kuperman', 'a10', '"Age: 3"', 'Age: 3', '3', temp='0.0', code='0'),
        t10c('aoa_kuperman', 'b10', '[RETRY_S2] "5"', '5', '5', temp='0.0', code='2'),
        t11('aoa_kuperman', 'a11', '"7"', '7', '7', temp='0.0', code='0'),
        t11('aoa_kuperman', 'b11', '[RETRY_S4] "no, sorry"', 'no, sorry', 'NO_NUMBER_FOUND', temp='0.0', code='4'),
    ]
    write_raw(path, H10_RETRY, rows)
    df, unrecognised = read(path)
    assert unrecognised == []
    assert len(df) == 4
    assert list(df.columns) == H9 + ['attempt_type']
    expected = {  # word: (raw_response, cleaned_text, cleaned_rating, temperature, attempt_type)
        'a10': ('"Age: 3"', 'Age: 3', '3', '0.0', 'zero_shot'),
        'b10': ('[RETRY_S2] "5"', '5', '5', '0.0', 'retry_s2_parse'),
        'a11': ('"7"', '7', '7', '0.0', 'zero_shot'),
        'b11': ('[RETRY_S4] "no, sorry"', 'no, sorry', 'NO_NUMBER_FOUND', '0.0', 'retry_s4_refusal'),
    }
    for word, values in expected.items():
        for col, value in zip(['raw_response', 'cleaned_text', 'cleaned_rating', 'temperature', 'attempt_type'], values):
            assert cell(df, word, col) == value, (word, col, cell(df, word, col), value)


def test_endpoint_header_attempt_type(tmp):
    """Endpoint file: 10-column header ending in attempt_type, one layout (T10l)."""
    path = os.path.join(tmp, 'm_vllm_batched_hitemp.csv')
    rows = [t10l('valence_mohammad_positive', 'a', '"2"', '2', '2.0'),
            t10l('valence_mohammad_positive', 'b', '"x, y"', 'x, y', 'NO_NUMBER_FOUND')]
    write_raw(path, H10_LABEL, rows)
    df, unrecognised = read(path)
    assert unrecognised == [] and len(df) == 2
    assert list(df.columns) == H9 + ['attempt_type']
    assert cell(df, 'a', 'cleaned_rating') == '2.0' and cell(df, 'a', 'attempt_type') == 'zero_shot'
    assert cell(df, 'b', 'raw_response') == '"x, y"' and cell(df, 'b', 'temperature') == '1.0'
    # header only
    path = os.path.join(tmp, 'e_vllm_batched.csv')
    write_raw(path, H10_LABEL, [])
    df, unrecognised = read(path)
    assert len(df) == 0 and unrecognised == []


def test_long_rows_of_unknown_layout_are_listed_not_used(tmp):
    """Rows with more fields than any layout (an unquoted comma), or with code and label in disagreement."""
    path = os.path.join(tmp, 'm_offline_temp1.0.csv')
    good = [t9('haptic_lancaster', 'a9', '"3"', '3', '3'), t11('haptic_lancaster', 'a11', '"5"', '5', '5')]
    lines = [','.join(H9)] + [','.join(r) for r in good] + [
        'm,offline_vllm,OFFLINE_GPU,haptic_lancaster,u1,I say 2, clearly,I say 2, clearly,2,1.0,0,zero_shot',   # 13 fields
        'm,offline_vllm,OFFLINE_GPU,haptic_lancaster,u2,3,3,3,1.0,2,zero_shot',                                  # code 2, label zero_shot
        'm,offline_vllm,OFFLINE_GPU,haptic_lancaster,u3,3,3,3,x,1.0,0,zero_shot',                                # 12 fields
    ]
    write_lines(path, lines)
    df, unrecognised = read(path)
    assert sorted(df['word']) == ['a11', 'a9']
    assert [u['line'] for u in unrecognised] == [4, 5, 6]
    assert [u['n_fields'] for u in unrecognised] == [13, 11, 12]
    assert all(u['file'] == 'm_offline_temp1.0.csv' for u in unrecognised)
    out = os.path.join(tmp, 'unrecognised.csv')
    assert pp.write_unrecognised_rows(out) == 3
    assert len(pd.read_csv(out)) == 3


def test_short_rows_of_unknown_layout_stop_the_run(tmp):
    """A row that pandas would read without complaint but that fits no layout must raise."""
    cases = {
        'T9 row with one unquoted comma under the 9-column header':
            (H9, 'm,offline_vllm,OFFLINE_GPU,haptic_lancaster,u,2, yes,2,2,1.0'),
        'row without temperature under the 9-column header':
            (H9, 'm,offline_vllm,OFFLINE_GPU,haptic_lancaster,u,2,2,2'),
        'T9 row under the retry_attempt header':
            (H10_RETRY, 'm,offline_vllm,OFFLINE_GPU,haptic_lancaster,u,2,2,2,1.0'),
        'T11 row under the attempt_type header':
            (H10_LABEL, 'm,vllm,url,haptic_lancaster,u,2,2,2,1.0,0,zero_shot'),
        'short row under the attempt_type header':
            (H10_LABEL, 'm,vllm,url,haptic_lancaster,u,2,2,2,1.0'),
    }
    for name, (header, bad_line) in cases.items():
        path = os.path.join(tmp, 'm_offline_temp1.0.csv')
        good = t9('n', 'a', '"3"', '3', '3') if header is H9 else (
            t10c('n', 'a', '"3"', '3', '3') if header is H10_RETRY else t10l('n', 'a', '"3"', '3', '3'))
        write_lines(path, [','.join(header), ','.join(good), bad_line])
        try:
            read(path)
        except ValueError:
            continue
        raise AssertionError(f"no error for: {name}")


def test_unknown_header_stops_the_run(tmp):
    path = os.path.join(tmp, 'm_offline_temp1.0.csv')
    write_lines(path, ['model_key,backend,norm,word,raw_response,cleaned_rating,temperature', 'm,b,n,w,3,3,1.0'])
    try:
        read(path)
    except ValueError:
        return
    raise AssertionError("no error for an unknown header")


def test_raw_files_are_grouped_in_the_fixed_order(tmp):
    """The files of a group come in RAW_FILE_ORDER whatever the directory order is; unlisted files follow by name."""
    names = ['phi_4_vllm_batched_hitemp.csv', 'phi_4_offline_temp1.0.csv', 'qwen32b_offline_temp1.0.csv',
             'qwen32b_vllm_batched_hitemp.csv', 'phi_4_vllm_batched_hitemp_shard1of2.csv',
             'phi_4_vllm_batched_hitemp_shard0of2.csv', 'gptoss_120b_offline_temp0.0.csv', 'gptoss_120b_vllm_batched.csv']
    for name in names:
        write_raw(os.path.join(tmp, name), H10_LABEL, [])
    groups = pp.get_file_groups(tmp)
    order = {k: [os.path.basename(f) for f in v] for k, v in groups.items()}
    assert order[('phi_4', 'stochastic')] == ['phi_4_offline_temp1.0.csv', 'phi_4_vllm_batched_hitemp.csv',
                                               'phi_4_vllm_batched_hitemp_shard0of2.csv', 'phi_4_vllm_batched_hitemp_shard1of2.csv']
    assert order[('qwen32b', 'stochastic')] == ['qwen32b_vllm_batched_hitemp.csv', 'qwen32b_offline_temp1.0.csv']
    assert order[('gptoss_120b', 'deterministic')] == ['gptoss_120b_vllm_batched.csv', 'gptoss_120b_offline_temp0.0.csv']


def test_assert_numeric_temperature():
    ok = pd.DataFrame({'temperature': [1.0, '1.1', '0.0']})
    pp.assert_numeric_temperature(ok, 'ok')
    for bad_value in ['zero_shot', 'retry_s4_refusal', None, '']:
        bad = pd.DataFrame({'temperature': [1.0, bad_value]})
        try:
            pp.assert_numeric_temperature(bad, 'bad')
        except AssertionError:
            continue
        raise AssertionError(f"no error for temperature {bad_value!r}")


SCALES = {
    'gustatory_lancaster': {'min': 0.0, 'max': 5.0, 'type': 'continuous', 'valid_values': None},
    'aoa_kuperman': {'min': 1.0, 'max': 99.0, 'type': 'continuous', 'valid_values': None},
    'aoa_brysbaert': {'min': 4.0, 'max': 16.0, 'type': 'discrete', 'valid_values': [4.0, 6.0, 8.0, 10.0, 12.0, 13.0, 16.0]},
    'valence_mohammad': {'min': -3.0, 'max': 3.0, 'type': 'continuous', 'valid_values': None},
}


def run_step0(tmp, files, condition='stochastic', vocab=('w',)):
    """Run step 0 on raw files given as {file name: (header, rows)}; return (cleaned rows, statistics)."""
    raw_dir = os.path.join(tmp, 'raw'); clean_dir = os.path.join(tmp, 'clean')
    os.makedirs(raw_dir, exist_ok=True)
    for name, (header, rows) in files.items():
        write_raw(os.path.join(raw_dir, name), header, rows)
    old = pp.CLEAN_DATA_DIR
    pp.CLEAN_DATA_DIR = clean_dir
    try:
        pp.UNRECOGNISED_ROWS.clear()
        stats, _, _ = pp.analyze_and_clean_group('m', condition, [os.path.join(raw_dir, n) for n in files], SCALES, list(vocab))
    finally:
        pp.CLEAN_DATA_DIR = old
    out = pd.read_csv(os.path.join(clean_dir, condition, f'm_{condition}.csv'), keep_default_na=False, dtype=str)
    return out, stats


def test_step0_end_to_end(tmp):
    """
    Step 0 on a small offline file with all three layouts: the rating is the
    answer the response states, every row without a valid rating has its
    reason, and every cleaned row has a numeric temperature.
    """
    g = 'gustatory_lancaster'
    hand_back = 'I cannot taste. Please choose a number from 0 to 5 yourself.'
    rows = [t9(g, 'full', '"1"', '1', '1') for _ in range(5)]            # word "full": five ratings
    rows.append(t9(g, 'full', '"2"', '2', '2'))                             # a sixth one is not kept
    rows += [t9(g, 'late', '"2"', '2', '2') for _ in range(3)]            # word "late": three ratings, then ...
    rows += [
        t9(g, 'late', json.dumps(hand_back), hand_back, '0'),             # a number in the text, no answer
        t10c(g, 'late', '[RETRY_S2] "5"', '5', '5', code='2'),
        t11(g, 'late', json.dumps(REFUSAL), REFUSAL, 'NO_NUMBER_FOUND', code='0'),
        t11(g, 'late', '[RETRY_S4] "I cannot taste, so I would rate it 4."', 'I cannot taste, so I would rate it 4.', '4', code='4'),
        t11(g, 'late', '"9"', '9', '9', code='0'),                        # not on the scale 0-5
        t11(g, 'late', '"3\\n\\nOn reflection: Rating: 1"', '3', '3', code='0'),
        t11(g, 'late', '""', '', 'NO_NUMBER_FOUND', code='0'),
        t11(g, 'late', '"analysisThe user wants a number from 0 to 5. Maybe 2"', '', '2', code='0'),
        t11(g, 'late', '"analysisMaybe 2 or 3.assistantfinal3"', '3', '3', code='0'),   # more than five: not kept
        t9('aoa_kuperman', 'late', '"18 months"', '18 months', '18'),
        t9('aoa_kuperman', 'late', '"-1"', '-1', '1'),
        t9('aoa_kuperman', 'late', '"Age: 6"', 'Age: 6', '6'),
        t9('aoa_kuperman', 'late', '"analysisAround six.assistantfinal6"', '6', '6'),
    ]
    out, stats = run_step0(tmp, {'m_offline_temp1.0.csv': (H9, rows)}, vocab=('full', 'late'))
    assert list(out.columns) == pp.OUTPUT_COLUMNS
    assert len(out) == len(rows) - 2                                        # all rows but the two beyond the cap
    assert pd.to_numeric(out['temperature'], errors='coerce').notna().all()
    assert (out['endpoint_url'] == '').all()
    assert (out['model'] == 'm').all()

    valid = out[out['is_effective_valid'] == 'True']
    assert (valid['invalid_reason'] == '').all()
    assert (out[out['is_effective_valid'] == 'False']['invalid_reason'] != '').all()
    full = valid[(valid['word'] == 'full')]
    assert sorted(full['rating_val'].astype(float)) == [1.0] * 5
    late = out[(out['word'] == 'late') & (out['norm'] == g)]
    assert sorted(valid[(valid['word'] == 'late') & (valid['norm'] == g)]['rating_val'].astype(float)) == [2.0, 2.0, 2.0, 4.0, 5.0]
    assert sorted(late['invalid_reason']) == sorted(
        [''] * 5 + ['no_stated_answer', 'no_stated_answer', 'out_of_scale', 'two_answers', 'no_response', 'no_final_channel'])
    assert set(late['attempt_type']) == {'zero_shot', 'retry_s2_parse', 'retry_s4_refusal'}

    # the fields of the raw row are kept as they were stored
    row = late[late['cleaned_text'] == hand_back].iloc[0]
    assert row['cleaned_rating'] == '0' and row['rating_val'] == '' and row['invalid_reason'] == 'no_stated_answer'
    assert row['attempt_type'] == 'zero_shot' and float(row['temperature']) == 1.0
    row = late[late['invalid_reason'] == 'out_of_scale'].iloc[0]
    assert float(row['rating_val']) == 9.0 and row['is_outlier'] == 'True' and row['is_effective_valid'] == 'False'
    row = late[late['invalid_reason'] == 'two_answers'].iloc[0]
    assert row['rating_val'] == '' and row['cleaned_rating'] == '3'

    aoa = out[out['norm'] == 'aoa_kuperman']
    assert sorted(aoa['invalid_reason']) == ['', '', 'not_in_years', 'out_of_scale']
    assert sorted(aoa[aoa['is_effective_valid'] == 'True']['rating_val'].astype(float)) == [6.0, 6.0]
    # a response in the channel format that gave a rating is replaced by a placeholder; one that gave none is kept
    assert sorted(aoa[aoa['is_effective_valid'] == 'True']['raw_response']) == ['"Age: 6"', '[VERBOSE_CLEANED]']
    assert (late[late['invalid_reason'] == 'no_final_channel']['raw_response'].str.startswith('"analysis')).all()

    counts = stats['reason_counts']
    assert counts[(g, 'valid')] == 12 and counts[(g, 'no_stated_answer')] == 2 and counts[(g, 'out_of_scale')] == 1
    assert counts[('aoa_kuperman', 'not_in_years')] == 1 and counts[('aoa_kuperman', 'out_of_scale')] == 1
    assert set(counts.index.get_level_values('invalid_reason')) <= set(pp.INVALID_REASONS) | {'valid'}


def test_step0_later_valid_row_fills_the_slot(tmp):
    """
    The cap counts valid ratings only: a row of the first file that states no
    answer does not take one of the five places, a later row of the second
    file does.  The deterministic condition keeps one valid rating per word.
    """
    g = 'gustatory_lancaster'
    cut = '"analysisWe need to rate the word. The scale is 0 to 5. It could be 1"'
    offline = [t10c(g, 'w', '"3"', '3', '3', code='0') for _ in range(3)] + [t10c(g, 'w', cut, '', '1', code='0') for _ in range(2)]
    endpoint = [t10l(g, 'w', '"4"', '4', '4') for _ in range(4)]
    out, _ = run_step0(tmp, {'m_offline_temp1.0.csv': (H9, offline), 'm_vllm_batched_hitemp.csv': (H10_LABEL, endpoint)})
    assert list(out.columns) == pp.OUTPUT_COLUMNS and (out['endpoint_url'] == '').all()
    valid = out[out['is_effective_valid'] == 'True']
    assert list(valid['rating_val'].astype(float)) == [3.0, 3.0, 3.0, 4.0, 4.0]
    assert list(valid['backend']) == ['offline_vllm'] * 3 + ['vllm'] * 2
    assert list(out[out['is_effective_valid'] == 'False']['invalid_reason']) == ['no_final_channel'] * 2
    assert len(out) == 7

    det = [t10c(g, 'w', cut, '', '1', temp='0.0', code='0'), t10c(g, 'w', '[RETRY_S2] "2"', '2', '2', temp='0.0', code='2'),
           t10c(g, 'w', '[RETRY_S3] "5"', '5', '5', temp='0.1', code='3')]
    out, _ = run_step0(os.path.join(tmp, 'det'), {'m_offline_temp0.0.csv': (H10_RETRY, det)}, condition='deterministic')
    valid = out[out['is_effective_valid'] == 'True']
    assert list(valid['rating_val'].astype(float)) == [2.0] and list(valid['attempt_type']) == ['retry_s2_parse']
    assert len(out) == 2 and list(out.columns) == pp.OUTPUT_COLUMNS


def test_step0_valence_combines_stated_answers(tmp):
    """
    The rule is applied to each valence pole before the two are combined: the
    k-th stated positive rating of a word is paired with its k-th stated
    negative rating.  Pole rows are not part of the cleaned file; their
    reasons are in the statistics.
    """
    pos, neg = 'valence_mohammad_positive', 'valence_mohammad_negative'
    refusal = 'I cannot say how positive this word is.'
    rows = [
        t10l(pos, 'w', '"2"', '2', '2'),
        t10l(pos, 'w', json.dumps(refusal), refusal, 'NO_NUMBER_FOUND'),
        t10l(pos, 'w', '"Rating: 3"', 'Rating: 3', '3'),
        t10l(neg, 'w', '"1\\n\\nActually, Rating: 0"', '1', '1'),            # two answers
        t10l(neg, 'w', '"1"', '1', '1'),
        t10l(neg, 'w', '"0"', '0', '0'),
    ]
    out, stats = run_step0(tmp, {'m_vllm_batched_hitemp.csv': (H10_LABEL, rows)})
    assert list(out['norm']) == ['valence_mohammad', 'valence_mohammad']
    assert list(out['rating_val'].astype(float)) == [1.0, 3.0]            # 2 - 1 and 3 - 0
    assert (out['is_effective_valid'] == 'True').all() and (out['invalid_reason'] == '').all()
    counts = stats['reason_counts']
    assert counts[(pos, 'no_stated_answer')] == 1 and counts[(neg, 'two_answers')] == 1
    assert counts[('valence_mohammad', 'valid')] == 2


def _run_all():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    for name, func in tests:
        with tempfile.TemporaryDirectory() as tmp:
            if func.__code__.co_argcount:
                func(tmp)
            else:
                func()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")


try:  # pytest, if it is installed, supplies the temporary directory
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        return str(tmp_path)
except ImportError:
    pass

if __name__ == '__main__':
    _run_all()
