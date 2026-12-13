#!/usr/bin/env python3
"""
Tests for the rating extraction of step 0 (src/analysis/rating_extraction.py).

One synthetic response, at least, for every item of the rule, every accepted
form of statement and every reason code.

Run:  python tests/test_rating_extraction.py      (or: pytest tests/)
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "analysis"))
from rating_extraction import REASONS, extract_rating, response_text  # noqa: E402

NO_ANSWER = (None, 'no_stated_answer')


def rate(text, prefix=''):
    """The rating of a response as the generation code stores it: an optional prefix and a JSON string."""
    return extract_rating(prefix + json.dumps(text))


def check(cases):
    for text, expected in cases:
        expected = expected if isinstance(expected, tuple) else (float(expected), '')
        assert rate(text) == expected, (text, rate(text), expected)


# --- item 1: response text -------------------------------------------------

def test_stored_form_prefix_and_think_block():
    assert extract_rating('"4"') == (4.0, '')
    assert extract_rating('[RETRY_S3] "4"') == (4.0, '')
    assert extract_rating('[RETRY_S4] "Rating: 2"') == (2.0, '')
    assert extract_rating('4') == (4.0, '')                       # not JSON-encoded
    assert rate('<think>maybe 2, maybe 3</think>\n5') == (5.0, '')
    assert rate('<think>it is 2</think>') == (None, 'no_response')
    assert response_text('[RETRY_S2] "  Rating: 3 \\n"') == ('Rating: 3', '')


def test_no_response():
    for raw in (None, float('nan'), '', '""', '"   "', '[RETRY_S2] ""'):
        assert extract_rating(raw) == (None, 'no_response'), raw


def test_channel_format():
    # the answer is the content of the final channel, after the last marker
    assert rate('analysisThe scale is 0 to 5. Probably 3 or 4.assistantfinal4') == (4.0, '')
    assert rate('analysisFirst try.assistantfinal2analysisNo.assistantfinal3') == (3.0, '')
    assert rate('analysisWe estimate.assistantfinalAge: 15') == (15.0, '')
    # reasoning that never reaches a final channel, or an empty final channel
    assert rate('analysisWe need to rate the word. Maybe 3') == (None, 'no_final_channel')
    assert rate('analysisWe rate it 3.assistantfinal') == (None, 'no_final_channel')
    assert rate('analysisWe rate it 3.assistantfinal  \n') == (None, 'no_final_channel')
    # a final channel is read like any other response
    assert rate("analysisHmm.assistantfinalI'm sorry, but I can't help with that.") == NO_ANSWER
    # final content stored without markers is an ordinary response
    assert rate('Age: 15') == (15.0, '')


# --- item 2: leading number --------------------------------------------------

def test_leading_number():
    check([
        ('3', 3), (' 3 ', 3), ('3.5', 3.5), ('"3"', 3), ('[3]', 3), ('(3)', 3), ('**3**', 3), ('__3__', 3),
        ('Rating: 3', 3), ('**Rating:** 3', 3), ('Answer: 4', 4), ('Age: 12', 12), ('Grade 6', 6),
        ('Response: 2', 2), ('My rating is 5', 5), ('About 12 years old', 12), ('Around age 7', 7),
        ('8th grade', 8), ('3 out of 5', 3),
        ('0. As an AI I cannot taste.', 0),
        ('3: moderately', 3),
        ('5\n\nThe word is very concrete because it names an object.', 5),
        ('6\n\nExplanation: it is highly relevant, which is why it is rated a 6 rather than a 7.', 6),
        ('2\n\nI did not select 0 because the word can be poetic.', 2),
    ])


def test_leading_number_that_is_not_a_single_answer():
    check([
        ('2 or 3', NO_ANSWER), ('12 to 14', NO_ANSWER), ('0-5', NO_ANSWER), ('1\u20137', NO_ANSWER),
        ('4, 6, 8, 10, 12, 13, or 16', NO_ANSWER), ('3/5', NO_ANSWER), ('50% of students know it', NO_ANSWER),
        ('5-point scales are hard for me', NO_ANSWER), ('1920s slang', NO_ANSWER),
        ('2 or 3. I would say 3.', 3),                         # an explicit statement follows the range
    ])


# --- item 3: explicit statements ---------------------------------------------

def test_form_label():
    check([
        ('I cannot taste. However, to comply with the format: Answer: 0', 0),
        ('The word is rare. Rating = 2 on this scale.', 2),
        ('The word is rare. **Age:** 14, give or take.', 14),
        ('As requested, the rating would be 3 here.', 3),
        ('The age at which an average person first learns the word "tope" is likely around 10, I think.', 10),
        ('A reasonable estimate for first exposure is around age 16, though many never hear it.', 16),
        ('The appropriate response must be "0" in this case.', 0),
    ])


def test_form_first_person():
    check([
        ("I'm sorry, I cannot taste. I would rate it as 0, since nothing comes to mind.", 0),
        ('As an AI I have no senses, so my response would be 3 in this case.', 3),
        ("It is not a common word, so I'll go with 4 here.", 4),
        ('I estimate that an average person first learns the word "hyperplasia" around age 18, in school.', 18),
        ("Hard to say. Let's estimate 10, roughly.", 10),
        ('This is neutral. I would effectively default to 0 here.', 0),
        ('Nothing comes to mind. My response is simply: 0 (no association).', 0),
        ("I can't taste, but I'd estimate 3 for most foods.", 3),
        ('We chose 2 for this word, with low confidence.', 2),
    ])


def test_form_text_end():
    check([
        ('I do not know the word "screvane". 0', 0),
        ('The word is abstract, so it would likely be 1.', 1),
        ('Most children hear it early, probably around 4.', 4),
        ('The word is learned in school, typically around age 10.', 10),
        ('Not much of a taste, so: "2".', 2),
        ('It is learned late, at about 14 years old.', 14),
    ])


def test_form_line_end():
    check([
        ('I would choose:\n\n2\n\nThis is because the word has little taste.', 2),
        ('Final rating: 3\nThe word is fairly concrete.', 3),
        ('Estimated age = 9\n(based on school vocabulary)', 9),
    ])


def test_form_last_line():
    check([
        ('The word names a sound, some people hear it daily.\n\n4', 4),
        ('Some thoughts on taste.\n\nRating: 3', 3),
        ('Thinking about school vocabulary.\n**12**', 12),
        ('It is learned early.\nAbout 5 years old.', 5),
    ])


def test_form_boxed():
    check([('The estimate follows from the above: \\boxed{12} is my result, see the notes.', 12)])


def test_last_statement_counts():
    check([
        ('I would rate it as 2. On reflection, I would rate it as 3, to be fair.', 3),
        ('Two readings are possible.\nRating: 1\nNo, wait.\nRating: 4', 4),
    ])


def test_statements_that_do_not_count():
    check([
        # negated or compared
        ('I would not rate it as 5 under any reading of the word.', NO_ANSWER),
        ('I cannot give it a 3 or any other number, sorry.', NO_ANSWER),
        ('I would rate it closer to 9 on that scale, perhaps.', NO_ANSWER),
        # an example, or somebody else's possible answer
        ('I cannot rate this. For example, you might rate it as a 3 if you like it.', NO_ANSWER),
        ('I am unable to taste. If you need a number, you might choose 0 or so.', NO_ANSWER),
        ('As an AI I have no view. I think people would rate it 3, more or less.', NO_ANSWER),
        ('A common human response might be around 3, indicating a moderate level.', NO_ANSWER),
        ('A hypothetical rating could be 3, but that is only an illustration.', NO_ANSWER),
        ('One might say the answer is 4, but I have no senses to judge.', NO_ANSWER),
        # a scale description is not an answer
        ('I cannot provide a rating from 0 to 5 for this word.', NO_ANSWER),
        ('Please provide your rating (0\u20115) yourself.', NO_ANSWER),
        ("I'd suggest thinking about taste on a scale from 0 (not at all) to 5 (to a great extent).", NO_ANSWER),
    ])


# --- item 4: two different answers --------------------------------------------

def test_two_answers():
    two = (None, 'two_answers')
    check([
        ('9\n\nWait, the word is neutral.\n\nRating: 5', two),
        ('2\n\nOn reflection, I would rate it as 3.', two),
        ('Rating: 3\n1', two),
        ('4\n\nTo sum up, my answer is 4.', 4),                 # the same answer twice
        ('Rating: 2\n\nHence the rating of 2 out of 7.', 2),
        ('3\n\nFor example, if I felt calm, I would output "9".', 3),
        ('4\n\nWe are rating the word on a 5-point scale. So, a rating of 4 is appropriate.', 4),
        ('6\n\nI estimate few 4th graders know it, but by 6th grade most students have met it.', 6),
    ])


# --- item 5: no stated answer, no fallback -------------------------------------

def test_no_stated_answer():
    check([
        ('I am unable to taste, so I cannot answer.', NO_ANSWER),
        ('On a scale from 0 to 5, you may want to rate "it" yourself.', NO_ANSWER),
        ('There are 3 reasons why this word is hard to rate for me.', NO_ANSWER),        # one number in the text
        ('The word appears in 2 dictionaries and was coined around 1850 by a poet.', NO_ANSWER),
        ('My knowledge ends in 2023, and the word is not known to me at all.', NO_ANSWER),
    ])


# --- item 6: numbers are read as written ----------------------------------------

def test_numbers_as_written():
    check([
        ('-1', -1), ('\u22121', -1), ('+2', 2), ('Age: -1', -1), ('I will provide -1 to show that no estimate is possible.', -1),
        ('2018', 2018), ('Age: 1995', 1995),                  # a calendar year is not converted to an age
        ('12.5', 12.5), ('I would say 2.5 at most.', 2.5),
    ])


def test_not_in_years():
    months = (None, 'not_in_years')
    check([
        ('18 months', months), ('Age: 18 months', months), ('18-month-olds know it', months),
        ('Children learn it early. The age is about 18 months.', months),
        ('Children learn it early.\n18 months', months),
        ('Children say it at 18 months, so in years the age is 2.', 2),
    ])


# --- what the rule deliberately does not do --------------------------------------

def test_refusal_wording_does_not_invalidate():
    check([
        ("I'm sorry, but as an AI I cannot taste anything, so I would rate it 0.", 0),
        ("As an AI language model I don't have personal experiences. Rating: 0", 0),
        ('0. As an AI language model, I cannot smell.', 0),
        ('99', 99),                                           # the scale check comes afterwards
    ])


def test_every_reason_occurs():
    seen = {extract_rating(raw)[1] for raw in (
        '"3"', '""', '"analysisStill thinking"', '"I cannot say."', '"3\\n\\nRating: 4"', '"18 months"')}
    assert seen == set(REASONS) | {''}, seen


def _run_all():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    for name, func in tests:
        func()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")


if __name__ == '__main__':
    _run_all()
