"""Versioned financial amount scoring and question-level uncertainty estimates."""
import math
import re
from collections import Counter
from decimal import Decimal

PROTOCOL_ID = "financial_amount_v2"
MAX_NEW_TOKENS = 48
GENERATION = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False,
              "num_beams": 1, "until": ["\n"], "stop_on_eos": True}
AMOUNT = re.compile(r"(?P<currency>\$|USD\s*)?\s*(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<scale>thousand|million|billion|trillion)?", re.IGNORECASE)


def parse_amount(text):
    match = AMOUNT.fullmatch(text.strip().removesuffix('.').strip())
    if not match:
        return None
    scale = {None: 1, 'thousand': 10**3, 'million': 10**6, 'billion': 10**9, 'trillion': 10**12}
    return Decimal(match['number'].replace(',', '')) * scale[(match['scale'] or '').lower() or None]


def answer_metrics(response, answers, strict):
    """Missing USD markers are accepted numerically; other currencies are rejected.

    Only a whole amount is accepted: explanations and multiple amounts are not
    searched for a convenient match. Strict scoring is supplied unchanged.
    """
    clean = response.strip()
    value = parse_amount(clean)
    targets = [parse_amount(a.strip().rstrip(',')) for a in answers]
    normalized = int(value is not None and value in targets)
    compliant = int(clean.startswith('$') and AMOUNT.fullmatch(clean) is not None)
    if strict:
        category = 'correct'
    elif not clean:
        category = 'empty_answer'
    elif normalized:
        category = 'formatting_only'
    elif len(re.findall(r"\$\s*\d", clean)) > 1:
        category = 'ambiguous_response'
    elif value is not None:
        category = 'wrong_amount'
    else:
        category = 'malformed_response'
    return {'normalized_amount_accuracy': normalized, 'format_compliance': compliant,
            'error_category': category}


def accuracy_interval(values):
    """95% Wilson interval; questions are the observational units."""
    if not values:
        raise ValueError('Cannot summarize zero questions.')
    n, p, z = len(values), sum(values) / len(values), 1.959963984540054
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return {'accuracy': p, 'ci95': [max(0, center-half), min(1, center+half)]}


def qa_summary(samples):
    return {**{key: accuracy_interval([s[key] for s in samples])
               for key in ('acc', 'normalized_amount_accuracy', 'format_compliance')},
            'errors': dict(Counter(s['error_category'] for s in samples))}


def paired_summary(before, after):
    import numpy as np

    def indexed(samples):
        result = {s['doc']['id']: s for s in samples}
        if len(result) != len(samples):
            raise ValueError('Duplicate QA IDs.')
        return result
    base, adapted = indexed(before), indexed(after)
    if not base or base.keys() != adapted.keys():
        raise ValueError('Paired QA requires identical nonempty question sets.')
    for key in base:
        if base[key]['doc'] != adapted[key]['doc']:
            raise ValueError('Paired QA documents or answers differ.')
    output = {}
    for metric in ('acc', 'normalized_amount_accuracy', 'format_compliance'):
        counts = Counter((int(base[k][metric]), int(adapted[k][metric])) for k in base)
        n = len(base)
        transitions = [counts[(0, 0)], counts[(0, 1)], counts[(1, 0)], counts[(1, 1)]]
        draws = np.random.default_rng(42).multinomial(n, np.array(transitions) / n, size=10000)
        deltas = (draws[:, 1] - draws[:, 2]) / n
        output[metric] = {'change': (transitions[1]-transitions[2])/n,
                          'ci95': np.quantile(deltas, [.025, .975]).tolist(),
                          'improved': transitions[1], 'regressed': transitions[2],
                          'unchanged_correct': transitions[3], 'unchanged_wrong': transitions[0]}
    return output
