"""
Rating extraction for pipeline step 0: the number a model response states as its answer.
"""

import json
import re

# Why a response has no rating (step 0 adds 'out_of_scale' after the scale check)
REASONS = ('no_response', 'no_final_channel', 'no_stated_answer', 'two_answers', 'not_in_years')

_RETRY_PREFIX = re.compile(r'\[RETRY_S[0-9]\] ?')
_THINK_BLOCK = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)
FINAL_MARKER = 'assistantfinal'       # start of the final channel in the channel format
_REASONING_CHANNEL = 'analysis'       # a response in the channel format starts with this channel name

_NUM = r'(?<![^\W_])(?<!\.)[-+\u2212]?[0-9]+(?:\.[0-9]+)?'       # not the end of a word or of another number
_DASH = r'(?:-|\u2010|\u2011|\u2012|\u2013|\u2014|\u2212)'                                # hyphen, dashes, minus sign
_OPEN = r'[\s"\'\u201c\u201d\u2018\u2019\x60*_#>(\[{]*'            # whitespace, quotes, brackets, markdown
_CLOSE = r'[\s"\'\u201c\u201d\u2018\u2019\x60*_)\]}]*'
_UNIT = r'(?:\s*(?:years?(?:\s+old)?|yrs?|(?:st|nd|rd|th)(?:\s+grade)?|out\s+of\s+[0-9]+))?'
_HEDGE = r'(?:approximately|about|around|roughly|probably|likely|perhaps|maybe)'
_ANSWER_WORD = r'(?:answer|rating|response|score|estimate|guess|choice|age|grade(?:\s+level)?)'
_LABEL = (r'(?:(?:my|your|the|final|estimated)\s+)*'
          r'(?:answer|rating|rate|rated|response|score|estimate|number|level|age|grade(?:\s+level)?)\s*(?:[:=]|\bis\b)?')
_BE = r'(?:is|was|has\s+to\s+be|(?:would|will|might|may|could|should|must)\s+(?:[a-z]+\s+)?be)'
_VERB = (r'(?:(?:rat|giv|assign|choos|select|pick|estimat|guess|provid|suggest|enter|answer|output|mark)(?:e|es|ed|ing|s)?|'
         r'gave|chose|chosen|say|said|put|go(?:ing)?\s+with|went\s+with|settl(?:e|ed|ing)\s+on|default(?:s|ed|ing)?\s+to|'
         r'respond(?:ed|ing)?\s+with|opt(?:ed|ing)?\s+for)')
_SUBJECT = r"(?:I|we|let['\u2019]?s|let\s+us|let\s+me)"
# Between a statement and its number: a hedge and "age" or "grade" ("around age 12", "the age of 12")
_APPROACH = r'(?:' + _HEDGE + r'\s+){0,2}(?:(?:the\s+)?(?:age|grade)(?:\s+of)?\s+)?'
_SAME_SENTENCE = r'[^.!?\n0-9]'       # a statement and its number stand in one sentence, with no other number between

_BARE = re.compile(r'[-+\u2212]?[0-9]+(?:\.[0-9]+)?')
_LEADING = re.compile(r'' + _OPEN + r'(?:(?:' + _LABEL + r'|' + _HEDGE + r')' + _OPEN + r'){0,2}(' + _NUM + r')', re.I)
_LAST_LINE_REST = re.compile(_UNIT + _CLOSE + r'\.?' + _CLOSE, re.I)

# Statements of the answer (see extract_rating)
_LABEL_COLON = re.compile(r'\b' + _ANSWER_WORD + r'\b[*_"\'\u201d\u2019]*\s*[:=]\s*' + _APPROACH + _OPEN + r'(' + _NUM + r')', re.I)
_LABEL_BE = re.compile(r'\b' + _ANSWER_WORD + r'\b' + _SAME_SENTENCE + r'{0,80}?\b' + _BE + r'\b\s*:?\s*'
                       + _APPROACH + _OPEN + r'(' + _NUM + r')', re.I)
_FIRST_PERSON = re.compile(r'(?:\b' + _SUBJECT + r'\b(' + _SAME_SENTENCE + r'{0,40}?)\b' + _VERB + r'\b|\bmy\b(' + _SAME_SENTENCE + r'{0,30}?)\b'
                           + _ANSWER_WORD + r'\b)' + _SAME_SENTENCE + r'{0,120}?(' + _NUM + r')', re.I)
_TEXT_END = re.compile(r'(?:[,.!?:;)]|\b(?:be|is|as|of|a|an|around|about|age|grade))' + _OPEN + r'(' + _NUM + r')'
                       + _UNIT + _CLOSE + r'\.?' + _CLOSE + r'\Z', re.I)
_LINE_END = re.compile(r'[:=]' + _OPEN + r'(' + _NUM + r')' + _CLOSE + r'\.?' + _CLOSE + r'$', re.M)
_BOXED = re.compile(r'\\boxed\{\s*(' + _NUM + r')\s*\}')

# A number is not a single answer if it continues like this ...
_MONTHS = re.compile(r'\s*-?\s*months?\b', re.I)
_ORDINAL = re.compile(r'(?:st|nd|rd|th)\b(?!\s+(?!grade\b)[a-z])', re.I)      # "8th", "8th grade", not "8th graders"
_CONTINUES = re.compile(r'[0-9A-Za-z]|[.,/:][0-9]|\s*%|' + _DASH + r'[A-Za-z]|'
                        r'\s*(?:,|' + _DASH + r'|to\b|or\b|and\b)\s*[-+\u2212]?[0-9]', re.I)
# ... or if this stands before it: the start or end of a range or list, a negation or a comparison
_RANGE_END = re.compile(r'(?:[0-9]\s*(?:,|' + _DASH + r'|/|to|or|and|,\s*or|,\s*and)|\b(?:out\s+of|from|between))\s*\Z', re.I)
_NEGATED = re.compile(r"(?:\bnot|n['\u2019]t|\bthan|\binstead\s+of|\bcannot|\bunable\s+to|\bcloser?\s+to|\btowards?)"
                      r"(?:\s+[A-Za-z]+){0,5}\s+\Z", re.I)
# Wording that makes a statement not the model's own: an example, somebody else's possible answer, a negation
_EXAMPLE = r'\b(?:example|instance)\b'
_OTHERS = r'\b(?:you|your|humans?|participants?|respondents?|others|one\s+(?:might|may|would|could))\b'
_NOT_OWN = re.compile(_EXAMPLE + r'|' + _OTHERS + r'|\bhypothetical(?:ly)?\b', re.I)
_AS_EXAMPLE = re.compile(_EXAMPLE, re.I)
_NOT_STATED = re.compile(_OTHERS + r"|\b(?:they|their|someone|people|person|not|cannot|unable|never)\b|n['\u2019]t", re.I)
_SENTENCE_START = re.compile(r'[.!?\n]')


def _to_number(digits):
    return float(digits.replace('\u2212', '-'))


def _reading(text, start, end):
    """How the number text[start:end] can be read: 'single', 'months', or None (part of a range, list, percentage ...)."""
    rest = text[end:end + 16]
    if _MONTHS.match(rest):
        return 'months'
    if not _ORDINAL.match(rest) and _CONTINUES.match(rest):
        return None
    if _RANGE_END.search(text[max(0, start - 12):start]):
        return None
    return 'single'


def _sentence_before(text, position):
    """The part of the sentence that stands before position (at most 150 characters)."""
    return _SENTENCE_START.split(text[max(0, position - 150):position])[-1]


def _statements(text):
    """Explicit statements of an answer in text, as (position, value) in text order; value is a float or 'months'."""
    found = []

    def add(match, group, position=None):
        reading = _reading(match.string, match.start(group), match.end(group))
        if reading is not None:
            found.append((match.end(group) if position is None else position,
                          _to_number(match.group(group)) if reading == 'single' else 'months'))

    def negated(match, group):
        before = match.string[max(0, match.start(group) - 60):match.start(group)]
        return _NEGATED.search(before.rstrip('"\'*_\u201c\u2018( ') + ' ')

    for m in _LABEL_COLON.finditer(text):
        add(m, 1)
    for pattern in (_LABEL_BE, _TEXT_END):
        for m in pattern.finditer(text):
            if not _NOT_OWN.search(_sentence_before(text, m.start(1))) and not negated(m, 1):
                add(m, 1)
    m = _FIRST_PERSON.search(text)
    while m:                                      # every "I", "we", "let's" and "my" is tried
        if (not _NOT_STATED.search(m.group(1) or m.group(2) or '') and not negated(m, 3)
                and not _AS_EXAMPLE.search(_sentence_before(text, m.start()))):
            add(m, 3)
        m = _FIRST_PERSON.search(text, m.start() + 1)
    for m in _LINE_END.finditer(text):
        add(m, 1)
    for m in _BOXED.finditer(text):
        add(m, 1)
    lines = [line for line in text.split('\n') if line.strip()]
    if len(lines) > 1:
        m = _LEADING.match(lines[-1])
        if m and _LAST_LINE_REST.fullmatch(lines[-1], m.end(1)):
            add(m, 1, position=len(text))
        elif m and _MONTHS.match(lines[-1], m.end(1)):
            found.append((len(text), 'months'))
    return sorted(found, key=lambda f: f[0])


def response_text(raw_response):
    """
    The part of a stored response that can hold the answer: (text, '') or (None, reason).

    raw_response is the field as stored by the generation code: an optional
    [RETRY_Sn] prefix followed by the model output as a JSON string.
    """
    if not isinstance(raw_response, str):
        return None, 'no_response'
    text = _RETRY_PREFIX.sub('', raw_response, count=1) if raw_response.startswith('[RETRY_S') else raw_response
    if text.startswith('"'):
        try:
            decoded = json.loads(text)
            if isinstance(decoded, str):
                text = decoded
        except ValueError:
            pass
    if '<think' in text.lower():
        text = _THINK_BLOCK.sub('', text)
    text = text.strip()
    if not text:
        return None, 'no_response'
    if FINAL_MARKER in text:
        text = text.rsplit(FINAL_MARKER, 1)[1].strip()
        if not text:
            return None, 'no_final_channel'
    elif text.startswith(_REASONING_CHANNEL):
        return None, 'no_final_channel'
    return text, ''


def extract_rating(raw_response):
    """
    Return (rating, reason) for one stored response: the number the response
    states as its answer and '', or None and the reason why there is none.

    The rule, in this order:

    1. Response text.  The [RETRY_Sn] prefix and <think>...</think> blocks are
       removed.  A response in the channel format (it starts with the channel
       name "analysis" or contains the marker "assistantfinal") is reduced to
       its final channel, the text after the last "assistantfinal"; without
       this marker, or with nothing after it, the reason is 'no_final_channel'.
       An empty response gives 'no_response'.

    2. Leading number.  If the text starts with a number, that number is the
       stated answer.  Before the number there may be whitespace, quotes,
       brackets, markdown marks, an answer label ("Rating:", "Answer:",
       "Age:", "Grade", "Response:" ...) and a hedge ("approximately",
       "about", "around", "roughly", "probably", "likely", "perhaps", "maybe").

    3. Explicit statement.  If the text does not start with a number, the
       stated answer is the number of the last explicit statement in the text.
       An answer word is one of: answer, rating, response, score, estimate,
       guess, choice, age, grade.  These forms count:
         a. label:        an answer word, then ":" or "=", then the number
                          ("Answer: 4"); or an answer word and, within 80
                          characters, a form of "be" directly before the
                          number ("the rating would be 3")
         b. first person: "I", "we", "let's" or "let me" and, within 40
                          characters, a rating verb (rate, give, assign,
                          choose, select, pick, estimate, guess, provide,
                          suggest, enter, answer, output, mark, say, put, go
                          with, settle on, default to, respond with, opt for),
                          or "my" and, within 30 characters, an answer word;
                          the number is the next number of the same sentence,
                          at most 120 characters on
                          ("I would rate it as 0", "my response would be 3",
                          "I estimate that most people learn it around age 12")
         c. text end:     the text ends with a number that follows the end of
                          a sentence, a comma, colon, semicolon or bracket, or
                          one of "be", "is", "as", "of", "a", "an", "around",
                          "about", "age", "grade"
                          ("... which I cannot taste. 0", "... so probably around 12.")
         d. line end:     a line ends with ":" or "=" and a number, also when
                          the number stands alone on the next line
                          ("I would choose:" / "2" / "This is because ...")
         e. last line:    the last line is a number alone, with the same
                          optional label as in item 2 ("Rating: 3")
         f. boxed:        \boxed{4}
       In form a, hedges and "age" or "grade" may stand directly before the
       number ("is likely around age 12").
       A statement in running text (form b, form c and the second kind of
       form a) does not count
         - when its number is negated or compared: "not", "n't", "cannot",
           "unable to", "than", "instead of", "close to", "closer to" or
           "towards" stands up to five words before the number ("not a 7",
           "rather than 7", "closer to 9");
         - when it is an example or somebody else's possible answer: the
           sentence up to the number contains "example", "instance",
           "hypothetical", "you", "your", "human", "participants",
           "respondents", "others" or "one might" ("you might rate it as 3").
           In form b only "example" and "instance" count before the "I"; the
           other words, a negation, "they", "their", "someone", "people" and
           "person" count between the "I" and the verb ("I cannot give ...",
           "I think people would rate ...").

    4. Two different answers.  If the text starts with a number and its last
       explicit statement gives a different number, the reason is
       'two_answers'.

    5. No stated answer.  Everything else gives 'no_stated_answer'.  There is
       no fallback to the first or the last number in the text.

    6. Numbers are read as written, in ASCII digits with an optional sign and
       decimal point: "-1" is -1, a calendar year is that year.  A number is
       not a single answer, and is skipped in items 2 and 3, if it is part of
       a range or list ("2 or 3", "12 to 14", "0-5", "from 0", "4, 6, 8"), of
       a percentage or of a longer expression ("3/5", "1920s", "5-point",
       "4th graders"), or if it is the "5" of "3 out of 5".  It may carry a
       unit ("12 years old", "8th grade").  A number given in months gives
       'not_in_years'.

    Refusal wording does not by itself make a response invalid: a response
    that refuses and then states a number keeps that number.  Whether the
    rating lies on the scale of its norm is checked afterwards by step 0.
    """
    text, reason = response_text(raw_response)
    if text is None:
        return None, reason
    if _BARE.fullmatch(text):
        return _to_number(text), ''
    if not any(c in text for c in '0123456789'):
        return None, 'no_stated_answer'

    leading = None
    m = _LEADING.match(text)
    if m:
        reading = _reading(text, m.start(1), m.end(1))
        if reading == 'months':
            return None, 'not_in_years'
        if reading == 'single':
            leading = _to_number(m.group(1))

    statements = _statements(text)
    stated = statements[-1][1] if statements else None
    if leading is not None:
        if stated is not None and stated != leading:
            return None, 'two_answers'
        return leading, ''
    if stated is None:
        return None, 'no_stated_answer'
    if stated == 'months':
        return None, 'not_in_years'
    return stated, ''
