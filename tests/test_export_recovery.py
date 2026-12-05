import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.training_data import (
    _hdf5_outputs_ready,
    create_sample,
    export_hdf5,
    export_jsonl,
)


class TestExportRecovery(unittest.TestCase):
    def test_partial_jsonl_is_repaired_and_interruption_preserves_previous_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sample = create_sample([{'source': f'Company {i} revenue was $12 million. ' * 4}
                                    for i in range(10)], path / 'sample.json', count=10)
            output = path / 'text'
            export_jsonl(sample, output)
            original = (output / 'train.jsonl').read_bytes()
            (output / 'train.jsonl').write_bytes(b'{"text":')
            export_jsonl(sample, output)
            self.assertEqual((output / 'train.jsonl').read_bytes(), original)
            (output / 'jsonl_provenance.json').unlink()
            with patch('src.training_data.json.dumps', side_effect=RuntimeError('interrupted')), self.assertRaises(RuntimeError):
                export_jsonl(sample, output)
            self.assertEqual((output / 'train.jsonl').read_bytes(), original)
            self.assertFalse((output / '.jsonl.lock').exists())
            export_jsonl(sample, output)
            self.assertTrue((output / 'jsonl_provenance.json').exists())

    def test_corrupt_hdf5_not_reused(self):
        from src.tokenizer import DEFAULT_TOKENIZER, tokenizer_from_spec

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sample = create_sample([{'source': f'Company {i} revenue was $12 million. ' * 4}
                                    for i in range(10)], path / 'sample.json', count=10)
            target = path / 'hdf5'
            export_hdf5(sample, target, tokenizer_from_spec(DEFAULT_TOKENIZER), DEFAULT_TOKENIZER)
            self.assertTrue(_hdf5_outputs_ready(target, sample['sample_sha256']))
            (target / 'train.h5').write_bytes(b'corrupted')
            self.assertFalse(_hdf5_outputs_ready(target, sample['sample_sha256']))

    def test_failed_encoding_preserves_previous_export(self):
        from src.tokenizer import DEFAULT_TOKENIZER, tokenizer_from_spec

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sample = create_sample([{'source': f'Company {i} revenue was $12 million. ' * 4}
                                    for i in range(10)], path / 'sample.json', count=10)
            target = path / 'hdf5'
            tokenizer = tokenizer_from_spec(DEFAULT_TOKENIZER)
            export_hdf5(sample, target, tokenizer, DEFAULT_TOKENIZER)
            original = (target / 'train.h5').read_bytes()
            with patch('src.training_data._encode_batch', side_effect=RuntimeError('interrupted')), self.assertRaises(RuntimeError):
                export_hdf5(sample, target, tokenizer, DEFAULT_TOKENIZER)
            self.assertEqual((target / 'train.h5').read_bytes(), original)
            self.assertTrue(_hdf5_outputs_ready(target, sample['sample_sha256']))
            export_hdf5(sample, target, tokenizer, DEFAULT_TOKENIZER)

    def test_interrupted_publication_is_not_marked_complete(self):
        import os

        from src.tokenizer import DEFAULT_TOKENIZER, tokenizer_from_spec

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sample = create_sample([{'source': f'Company {i} revenue was $12 million. ' * 4}
                                    for i in range(10)], path / 'sample.json', count=10)
            target = path / 'hdf5'
            tokenizer = tokenizer_from_spec(DEFAULT_TOKENIZER)
            export_hdf5(sample, target, tokenizer, DEFAULT_TOKENIZER)
            replace = os.replace

            def fail_second(source, destination):
                if Path(destination).name == 'val.h5':
                    raise OSError('interrupted publication')
                return replace(source, destination)

            with patch('src.training_data.os.replace', side_effect=fail_second), self.assertRaises(OSError):
                export_hdf5(sample, target, tokenizer, DEFAULT_TOKENIZER)
            self.assertFalse(_hdf5_outputs_ready(target, sample['sample_sha256']))
            export_hdf5(sample, target, tokenizer, DEFAULT_TOKENIZER)
            self.assertTrue(_hdf5_outputs_ready(target, sample['sample_sha256']))


if __name__ == '__main__':
    unittest.main()
