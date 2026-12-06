"""Validation-only artifact selection, separate from rotating resume checkpoints."""
import hashlib
import json
import math
import tempfile
from pathlib import Path

from src.run_artifacts import write_json


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class ValidationTracker:
    def __init__(self, run_dir, protocol):
        self.root = Path(run_dir)
        self.path = self.root / 'checkpoint_selection.json'
        self.protocol = protocol
        self.identity = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            'schema_version': 1, 'validation_protocol': protocol,
            'validation_protocol_id': self.identity, 'best': None, 'final': None}
        if self.state['validation_protocol_id'] != self.identity:
            raise ValueError('Checkpoint selection validation protocol changed on resume.')

    def consider(self, loss, step, save, token_counts):
        if not isinstance(loss, (float, int)) or not math.isfinite(loss):
            raise ValueError('Best checkpoint requires finite validation loss.')
        best = self.state['best']
        if best is not None and loss >= best['validation_loss']:
            return False
        parent = self.root / 'best'
        parent.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=f'step_{step:08d}_', dir=parent))
        artifact = Path(save(folder))
        files = [artifact] if artifact.is_file() else sorted(p for p in artifact.rglob('*') if p.is_file())
        if not files:
            raise ValueError('Best checkpoint save produced no artifacts.')
        candidate = {'path': str(artifact.relative_to(self.root)), 'step': step,
                     'validation_loss': loss, 'reason': 'lowest_fixed_validation_loss',
                     'token_counts': dict(token_counts),
                     'sha256': {str(p.relative_to(self.root)): digest_file(p) for p in files}}
        self.state['best'] = candidate
        write_json(self.path, self.state)
        return True

    def finish(self, artifact, step, loss, token_counts):
        self.state['final'] = {'path': str(Path(artifact).relative_to(self.root)), 'step': step,
                               'validation_loss': loss, 'reason': 'final_training_weights',
                               'token_counts': dict(token_counts)}
        write_json(self.path, self.state)


def select_checkpoint(run, which='final'):
    if which not in {'best', 'final'}:
        raise ValueError('Choose best or final checkpoint.')
    root = Path(run['training_config']['run_dir'])
    selection_path = root / 'checkpoint_selection.json'
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    info = selection.get(which)
    if which == 'best' and not info:
        raise ValueError(f'{run["label"]}: no recorded validation-best checkpoint; use final or retrain.')
    if which == 'best':
        identity = hashlib.sha256(json.dumps(selection['validation_protocol'], sort_keys=True).encode()).hexdigest()
        if identity != selection.get('validation_protocol_id') or not info.get('sha256'):
            raise ValueError('Validation-best selection protocol or hashes are invalid.')
    if info:
        artifact = (root / info['path']).resolve()
        if not artifact.is_relative_to(root.resolve()):
            raise ValueError('Selected checkpoint escapes run directory.')
        for filename, digest in info.get('sha256', {}).items():
            source = (root / filename).resolve()
            if not source.is_relative_to(root.resolve()) or digest_file(source) != digest:
                raise ValueError('Validation-best artifact changed.')
    else:
        artifact = root / ('model/model.pt' if run.get('kind') == 'scratch' else 'adapter')
        metrics_path, counts_path = root / 'metrics.json', root / 'token_counts.json'
        metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        counts = json.loads(counts_path.read_text()) if counts_path.is_file() else metrics.get('training', {})
        info = {'path': str(artifact.relative_to(root)), 'step': counts.get('optimizer_steps'),
                'validation_loss': metrics.get('adapted', {}).get('eval_loss'),
                'token_counts': {k: counts[k] for k in ('training_input_tokens', 'supervised_targets', 'optimizer_steps') if k in counts},
                'reason': 'legacy_final_weights; best evidence unavailable'}
    if not artifact.exists():
        raise ValueError(f'Selected checkpoint missing: {artifact}')
    run['selected_checkpoint'] = {**info, 'choice': which,
                                   'validation_protocol': selection.get('validation_protocol'),
                                   'validation_protocol_id': selection.get('validation_protocol_id')}
    if run.get('kind') == 'scratch':
        run['checkpoint_file'] = str(artifact)
    else:
        run['adapter'] = str(artifact)
        run['adapter_sha256'] = digest_file(artifact / 'adapter_model.safetensors')
    return run
