"""Audit a frozen suite against every compared experiment's train/validation data."""
import json
from pathlib import Path

from src.financial_eval import audit_suite, suite_digest
from src.qa_protocol import PROTOCOL_ID
from src.training_data import load_sample
from src.validation_checkpoints import digest_file


def experiment_union(experiments):
    if not experiments:
        raise ValueError('List every compared experiment.')
    excluded, participants, sources = set(), [], set()
    for experiment in experiments:
        prepared = experiment.prepared()
        sample = load_sample(experiment.definition()['data']['sample'], set())
        excluded.update(doc['sha256'] for doc in sample['documents'])
        sources.add((sample['source_id'], sample['source_revision']))
        manifests = {}
        for entries in experiment.registry()['runs'].values():
            for entry in entries.values():
                path = Path(entry['path']) / 'split_manifest.json'
                if not path.is_file():
                    if entry['status'] == 'complete':
                        raise ValueError(f'Completed run has no split manifest: {path}')
                    continue
                manifest = json.loads(path.read_text())
                if set(manifest) != {'train', 'eval'}:
                    raise ValueError(f'Incomplete split manifest: {path}')
                excluded.update(row['sha256'] for split in manifest.values() for row in split)
                manifests[str(path)] = digest_file(path)
        participants.append({'experiment': experiment.name,
                             'sample_sha256': prepared['sample_sha256'], 'manifest_sha256': manifests})
    if len(sources) != 1:
        raise ValueError('Compared experiments must use one source revision.')
    return excluded, participants, next(iter(sources))


def audit_shared_suite(suite_path, experiments):
    suite_path = Path(suite_path)
    suite = json.loads(suite_path.read_text())
    frozen = json.loads((suite_path.parent / 'freeze.json').read_text())
    if suite_digest(suite) != frozen['suite_sha256']:
        raise ValueError('Candidate frozen suite changed.')
    excluded, participants, source = experiment_union(experiments)
    if source[1] != suite['dataset_sha']:
        raise ValueError('Shared suite and experiments must use the same source revision.')
    audit_suite(suite, excluded)
    return {'schema_version': 1, 'suite_sha256': suite_digest(suite), 'protocol_id': PROTOCOL_ID,
            'participants': participants, 'excluded_document_count': len(excluded),
            'excluded_hashes_sha256': suite_digest(sorted(excluded)),
            'scope': 'Exact document hashes across every listed sample and saved training/validation split; no near-duplicate guarantee.'}
