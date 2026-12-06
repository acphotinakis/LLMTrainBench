"""Read saved financial evaluations without loading models or executing snapshots."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / 'llm_flow_evaluation/results'
DEFAULT_RUN = RESULTS_ROOT / 'financial_pilot_v1_20261127_213759_273737'
Record = dict[str, Any]


@dataclass
class EvaluationResults:
    rows: list[Record]
    qa: list[Record]
    prose: list[Record]
    config: Record
    issues: list[str]


def load_results(path: Path) -> EvaluationResults:
    """Load summaries and normalized samples; flag incomplete or mismatched runs."""
    rows = json.loads((path / 'comparison.json').read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('comparison.json must contain a nonempty list of results.')
    required = {'model', 'mode', 'suite_sha256', 'qa_accuracy', 'bits_per_byte',
                'seconds', 'peak_allocated_gib', 'question_count', 'document_count'}
    for row in rows:
        if not required.issubset(row):
            raise ValueError('A comparison row is missing required evaluation fields.')
    keys = [(r['model'], r['mode']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate model/mode rows in comparison.json.')
    config_path = path / 'evaluation_config.json'
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    evidence_path = path / 'training_summary.json'
    if evidence_path.is_file():
        config['training_summary'] = json.loads(evidence_path.read_text())
    improvement_path = path / 'improvement.json'
    improvements = json.loads(improvement_path.read_text()) if improvement_path.exists() else []
    paired = {r['model']: r.get('qa_paired') for r in improvements}
    for row in rows:
        if row['mode'] == 'adapted' and paired.get(row['model']):
            row['qa_paired'] = paired[row['model']]
    qa, prose, issues = [], [], []
    hashes = {r['suite_sha256'] for r in rows}
    if len(hashes) != 1 or (config.get('suite_sha256') and config['suite_sha256'] not in hashes):
        issues.append('Suite hashes differ. Cross-suite adaptation deltas are disabled.')
    for row in rows:
        # Discover only immediate run folders; model labels never become arbitrary paths.
        folders = {p.name: p for p in path.iterdir() if p.is_dir()}
        folder = folders.get(f"{row['model']}_{row['mode']}")
        sample_path = folder / 'samples.jsonl' if folder else None
        if sample_path is None or not sample_path.exists():
            issues.append(f"Missing samples for {row['model']} / {row['mode']}.")
            continue
        counts = {'financial_qa': 0, 'financial_prose': 0}
        with sample_path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                sample = json.loads(line)
                doc = sample['doc']
                common = {'model': row['model'], 'mode': row['mode'], 'id': doc['id']}
                task = sample['task']
                if task == 'financial_qa':
                    responses = sample.get('filtered_resps', [])
                    qa.append({**{k: sample[k] for k in ('normalized_amount_accuracy', 'format_compliance', 'error_category') if k in sample},
                               **common, 'context': doc['context'], 'question': doc['question'],
                               'answers': doc['answers'], 'response': responses[0] if responses else '',
                               'correct': sample['acc'], 'category': doc.get('category', 'Unknown')})
                elif task == 'financial_prose':
                    ll, size = sample['bits_per_byte']
                    prose.append({**common, 'text': doc['text'], 'log_likelihood': ll,
                                  'bytes': size, 'bits_per_byte': -ll / (size * math.log(2))})
                if task in counts:
                    counts[task] += 1
        if counts['financial_qa'] != row['question_count'] or counts['financial_prose'] != row['document_count']:
            issues.append(f"Sample counts disagree with summary for {row['model']} / {row['mode']}.")
    return EvaluationResults(rows, qa, prose, config, issues)


def paired_changes(rows: list[Record]) -> list[Record]:
    """Compute adapted minus baseline only for matching suites and sample counts."""
    if any('test' in r for r in rows):
        return [{**change, 'test': test}
                for test in sorted({r.get('test', '') for r in rows})
                for change in paired_changes([{k: v for k, v in r.items() if k != 'test'}
                                              for r in rows if r.get('test', '') == test])]
    indexed = {(r['model'], r['mode']): r for r in rows}
    changes = []
    for model in sorted({r['model'] for r in rows}):
        base, adapted = indexed.get((model, 'baseline')), indexed.get((model, 'adapted'))
        if base is None or adapted is None:
            continue
        if any(base[k] != adapted[k] for k in ('suite_sha256', 'question_count', 'document_count')):
            continue
        if base.get('protocol_id', 'legacy') != adapted.get('protocol_id', 'legacy'):
            continue
        changes.append({'model': model, 'qa_change_pp': 100 * (adapted['qa_accuracy'] - base['qa_accuracy']),
                        'bpb_change': adapted['bits_per_byte'] - base['bits_per_byte'],
                        'bpb_reduction_pct': 100 * (1 - adapted['bits_per_byte'] / base['bits_per_byte'])
                        if base['bits_per_byte'] else None,
                        'seconds_change': adapted['seconds'] - base['seconds'],
                        'memory_change_gib': adapted['peak_allocated_gib'] - base['peak_allocated_gib']
                        if adapted['peak_allocated_gib'] is not None and base['peak_allocated_gib'] is not None else None})
        for metric, stats in adapted.get('qa_paired', {}).items():
            changes[-1].update({f'{metric}_change_pp': 100 * stats['change'],
                               f'{metric}_ci95_low_pp': 100 * stats['ci95'][0],
                               f'{metric}_ci95_high_pp': 100 * stats['ci95'][1],
                               **{f'{metric}_{key}': stats[key] for key in
                                  ('improved', 'regressed', 'unchanged_correct', 'unchanged_wrong')}})
    return changes


def paired_questions(samples: list[Record], model: str) -> list[Record]:
    """Align question IDs, keeping missing or changed questions explicitly unpaired."""
    if any('test' in r for r in samples):
        return [{**question, 'test': test}
                for test in sorted({r.get('test', '') for r in samples})
                for question in paired_questions([{k: v for k, v in r.items() if k != 'test'}
                                                  for r in samples if r.get('test', '') == test], model)]
    groups: dict[str, dict[str, Record]] = {}
    for sample in samples:
        if sample['model'] == model:
            groups.setdefault(sample['id'], {})[sample['mode']] = sample
    rows = []
    for question_id, modes in sorted(groups.items()):
        base, adapted = modes.get('baseline'), modes.get('adapted')
        doc = base or adapted
        assert doc is not None
        transition = 'Unpaired'
        if base is not None and adapted is not None and all(base[k] == adapted[k] for k in ('context', 'question', 'answers')):
            before, after = base['correct'], adapted['correct']
            transition = ('Improved' if after > before else 'Regressed' if after < before
                          else 'Both correct' if after else 'Both incorrect')
        rows.append({'id': question_id, 'question': doc['question'], 'context': doc['context'],
                     'answers': doc['answers'], 'transition': transition,
                     'baseline_response': base['response'] if base else None,
                     'adapted_response': adapted['response'] if adapted else None,
                     'baseline_correct': base['correct'] if base else None,
                     'adapted_correct': adapted['correct'] if adapted else None})
    return rows


def discover_tests(root: Path = RESULTS_ROOT) -> list[Path]:
    """Find completed or partial comparison exports, including nested test folders."""
    paths = {p.parent for p in root.rglob('comparison.json')}
    if root == RESULTS_ROOT:
        paths.update(p.parent for p in (ROOT / 'experiments').glob('*/evaluations/*/results/comparison.json'))
    return sorted(paths, reverse=True)


def load_collection(paths: list[Path], root: Path = RESULTS_ROOT) -> EvaluationResults:
    """Combine runs while retaining test identity on every row and sample."""
    combined = EvaluationResults([], [], [], {'tests': {}}, [])
    for path in paths:
        test = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        try:
            data = load_results(path)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            combined.issues.append(f'{test}: Could not load results: {error}')
            continue
        for field in ('rows', 'qa', 'prose'):
            getattr(combined, field).extend({**row, 'test': test} for row in getattr(data, field))
        combined.config['tests'][test] = data.config
        combined.issues.extend(f'{test}: {issue}' for issue in data.issues)
    return combined


def aggregate_results(data: EvaluationResults) -> list[Record]:
    """Pool QA by question count and prose by actual UTF-8 bytes across tests.

    Repeated questions count as repeated observations. Keep model IDs and dtypes
    separate; duration is summed and memory is the maximum observed allocation.
    Missing prose samples make pooled BPB unavailable rather than biasing its mean.
    """
    groups: dict[tuple, list[Record]] = {}
    for row in data.rows:
        key = (row['model'], row['mode'], row.get('model_id'), row.get('dtype'),
               row['suite_sha256'], row.get('protocol_id', 'legacy'), row.get('checkpoint_choice'))
        groups.setdefault(key, []).append(row)
    pooled = []
    for rows in groups.values():
        first = rows[0]
        identities = {(r['test'], r['model'], r['mode']) for r in rows}
        passages = [p for p in data.prose if (p['test'], p['model'], p['mode']) in identities]
        questions = sum(r['question_count'] for r in rows)
        documents = sum(r['document_count'] for r in rows)
        byte_count = sum(p['bytes'] for p in passages)
        bpb = (-sum(p['log_likelihood'] for p in passages) / (byte_count * math.log(2))
               if byte_count and len(passages) == documents else None)
        pooled.append({
            'model': first['model'], 'mode': first['mode'], 'model_id': first.get('model_id'),
            'dtype': first.get('dtype'), 'test_count': len(rows),
            'protocol_id': first.get('protocol_id', 'legacy'),
            'suite_sha256': first['suite_sha256'],
            'checkpoint_choice': first.get('checkpoint_choice'),
            'suite_count': len({r['suite_sha256'] for r in rows}),
            'qa_accuracy': sum(r['qa_accuracy'] * r['question_count'] for r in rows) / questions if questions else None,
            'bits_per_byte': bpb, 'question_count': questions, 'document_count': documents,
            'seconds': sum(r['seconds'] for r in rows),
            'peak_allocated_gib': max((r['peak_allocated_gib'] for r in rows
                                       if r['peak_allocated_gib'] is not None), default=None),
        })
        for metric in ('normalized_amount_accuracy', 'format_compliance'):
            if all(metric in r for r in rows):
                pooled[-1][metric] = sum(r[metric] * r['question_count'] for r in rows) / questions if questions else None
    return pooled


def infer_size_label(name: str) -> str | None:
    lower = name.lower()
    for size in ('small', 'medium', 'large'):
        if size in lower:
            return size
    return None


def qa_transition_summary(samples: list[Record]) -> list[Record]:
    """Count paired QA outcome transitions per (test, model)."""
    tests = sorted({r.get('test', '') for r in samples}) if any('test' in r for r in samples) else ['']
    summary = []
    for test in tests:
        subset = [r for r in samples if r.get('test', '') == test] if test else samples
        for model in sorted({r['model'] for r in subset}):
            pairs = paired_questions(subset, model)
            counts = {k: 0 for k in ('Improved', 'Regressed', 'Both correct', 'Both incorrect', 'Unpaired')}
            for p in pairs:
                counts[p['transition']] = counts.get(p['transition'], 0) + 1
            row: Record = {
                'model': model,
                **counts,
                'net_flips': counts['Improved'] - counts['Regressed'],
                'total': len(pairs),
            }
            if test:
                row['test'] = test
            summary.append(row)
    return summary


def qa_by_category(samples: list[Record]) -> list[Record]:
    """Compute QA accuracy per (test, model, mode, category) and adapted-minus-baseline delta."""
    groups: dict[tuple[str, str, str, str], list[float]] = {}
    for s in samples:
        key = (s.get('test', ''), s['model'], s['mode'], s.get('category', 'Unknown'))
        groups.setdefault(key, []).append(float(s['correct']))
    rows = []
    for (test, model, mode, category), vals in sorted(groups.items()):
        row: Record = {
            'model': model, 'mode': mode, 'category': category,
            'qa_accuracy': sum(vals) / len(vals), 'question_count': len(vals),
        }
        if test:
            row['test'] = test
        rows.append(row)
    indexed = {(r.get('test', ''), r['model'], r['category'], r['mode']): r['qa_accuracy'] for r in rows}
    for r in rows:
        base = indexed.get((r.get('test', ''), r['model'], r['category'], 'baseline'))
        adapted = indexed.get((r.get('test', ''), r['model'], r['category'], 'adapted'))
        r['qa_change_pp'] = 100 * (adapted - base) if base is not None and adapted is not None else None
    return rows


def paired_passage_deltas(prose: list[Record]) -> list[Record]:
    """Pair baseline and adapted passage BPB scores per (test, model, id)."""
    groups: dict[tuple[str, str, str], dict[str, Record]] = {}
    for p in prose:
        key = (p.get('test', ''), p['model'], p['id'])
        groups.setdefault(key, {})[p['mode']] = p
    deltas = []
    for (test, model, pid), modes in sorted(groups.items()):
        base, adapted = modes.get('baseline'), modes.get('adapted')
        if base is None or adapted is None:
            continue
        row: Record = {
            'model': model, 'id': pid, 'bytes': adapted['bytes'],
            'baseline_bpb': base['bits_per_byte'],
            'adapted_bpb': adapted['bits_per_byte'],
            'bpb_change': adapted['bits_per_byte'] - base['bits_per_byte'],
        }
        if test:
            row['test'] = test
        deltas.append(row)
    return deltas


def _resolve_run_dir(raw_dir: str | None, root: Path = ROOT) -> Path | None:
    if not raw_dir:
        return None
    p = Path(raw_dir)
    if p.is_dir():
        return p
    rel = root / p
    return rel if rel.is_dir() else None


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_training_runs(config: Record, root: Path = ROOT) -> tuple[list[Record], list[Record]]:
    """Load training cost, throughput, parameter counts, and loss curves from run_dir artifacts."""
    summaries: list[Record] = []
    curves: list[Record] = []
    tests_cfg = config.get('tests', {}) if isinstance(config.get('tests'), dict) else {'': config}
    for test_name, test_cfg in tests_cfg.items():
        if not isinstance(test_cfg, dict):
            continue
        if 'training_summary' in test_cfg:
            for exported in test_cfg['training_summary']['runs']:
                summary = {k: v for k, v in exported.items() if k != 'curves'}
                summary['test'] = test_name
                summaries.append(summary)
                curves.extend({**row, 'model': exported['model'], 'test': test_name}
                              for row in exported.get('curves', []))
            continue
        for run_entry in test_cfg.get('runs', []):
            label = run_entry.get('label')
            raw_dir = run_entry.get('run_dir') or run_entry.get('training_config', {}).get('run_dir')
            if not raw_dir and run_entry.get('adapter'):
                raw_dir = str(Path(run_entry['adapter']).parent)
            run_dir = _resolve_run_dir(raw_dir, root=root)
            if not label or run_dir is None:
                continue
            metrics = _read_json_safe(run_dir / 'metrics.json') or {}
            token_counts = _read_json_safe(run_dir / 'token_counts.json') or {}
            run_cfg = _read_json_safe(run_dir / 'run_config.json') or {}
            trainer_log = _read_json_safe(run_dir / 'trainer_log.json') or []

            training = metrics.get('training', {}) if isinstance(metrics, dict) else {}
            tokens_seen = token_counts.get('training_input_tokens', training.get('training_input_tokens'))
            supervised = token_counts.get('supervised_targets', training.get('supervised_targets'))
            opt_steps = token_counts.get('optimizer_steps', training.get('optimizer_steps'))
            runtime = (
                training.get('wall_seconds')
                or training.get('train_runtime')
                or training.get('training_seconds')
                or token_counts.get('training_seconds')
            )
            tps = (tokens_seen / runtime) if (tokens_seen and runtime and runtime > 0) else None
            perf_tps = [e.get('perf_train_tokens_per_second') for e in trainer_log
                        if isinstance(e, dict) and e.get('perf_train_tokens_per_second')]
            if tps is None and perf_tps:
                tps = perf_tps[-1]

            summary: Record = {
                'model': label,
                'kind': run_entry.get('kind', run_cfg.get('kind', 'peft')),
                'training_input_tokens': tokens_seen,
                'supervised_targets': supervised,
                'optimizer_steps': opt_steps,
                'train_runtime_seconds': runtime,
                'train_tokens_per_second': tps,
                'trainable_parameters': run_cfg.get('trainable_parameters'),
                'total_parameters': run_cfg.get('total_parameters'),
            }
            if test_name:
                summary['test'] = test_name
            summaries.append(summary)

            for entry in trainer_log:
                if not isinstance(entry, dict):
                    continue
                step = entry.get('step')
                if step is None:
                    continue
                if 'loss' in entry or 'eval_loss' in entry:
                    curve_row: Record = {
                        'model': label,
                        'step': step,
                        'training_input_tokens': entry.get('training_input_tokens'),
                        'loss': entry.get('loss'),
                        'eval_loss': entry.get('eval_loss'),
                    }
                    if test_name:
                        curve_row['test'] = test_name
                    curves.append(curve_row)
    return summaries, curves


def comparison_groups(rows):
    """Only equal frozen suite and explicit scoring protocol form a direct comparison."""
    groups = {}
    for row in rows:
        key = (row['suite_sha256'], row.get('protocol_id', 'legacy_unversioned'))
        groups.setdefault(key, []).append(row)
    return groups


def direct_comparison_rows(data):
    """Keep each evaluated training artifact separate, including across sizes."""
    if len(comparison_groups(data.rows)) != 1:
        raise ValueError('Direct comparison requires matching suite and protocol identifiers.')
    if any('protocol_id' not in row for row in data.rows) and len({row.get('test') for row in data.rows}) > 1:
        raise ValueError('Legacy scoring protocol is unknown across evaluations.')
    return [{**row, 'test_count': 1, 'suite_count': 1} for row in data.rows]
