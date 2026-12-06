"""HF harness adapter enforcing the financial QA decoding contract."""
from copy import deepcopy

import torch
from lm_eval.models.huggingface import HFLM, stop_sequences_criteria

from src.qa_protocol import MAX_NEW_TOKENS


class FinancialHFLM(HFLM):
    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        if max_length - context.shape[1] < MAX_NEW_TOKENS:
            raise ValueError('Financial QA requires room for 48 new tokens.')
        config = deepcopy(self.model.generation_config)
        config.max_new_tokens = MAX_NEW_TOKENS
        config.do_sample = False
        config.num_beams = 1
        config.num_return_sequences = 1
        config.min_length = 0
        config.min_new_tokens = None
        config.temperature = 1.0
        config.top_p = 1.0
        config.top_k = 50
        config.pad_token_id = self.tokenizer.pad_token_id
        config.use_cache = True
        # Do not pass max_length: a model's inherited max_new_tokens otherwise
        # takes precedence over the harness's prompt-length + answer budget.
        generation_kwargs.pop('max_length', None)
        generation_kwargs.pop('max_new_tokens', None)
        generation_kwargs.pop('do_sample', None)
        generation_kwargs.pop('temperature', None)
        for key in ('num_beams', 'num_return_sequences', 'generation_config'):
            generation_kwargs.pop(key, None)
        # All decoding options live in one copied config; mixing a config with
        # generation keyword overrides is deprecated in newer Transformers.
        for key in ('top_p', 'top_k', 'min_length', 'min_new_tokens', 'use_cache', 'pad_token_id'):
            generation_kwargs.pop(key, None)
        criteria = stop_sequences_criteria(self.tokenizer, ['\n', *stop], context.shape[1], context.shape[0])
        with torch.autocast(device_type=self.device.type, dtype=self.mixed_precision_dtype,
                            enabled=self.mixed_precision_dtype is not None):
            output = self.model.generate(input_ids=context, generation_config=config,
                                         stopping_criteria=criteria,
                                         **generation_kwargs)
        if output.shape[1] - context.shape[1] > MAX_NEW_TOKENS:
            raise ValueError('Model exceeded financial QA generation budget.')
        return output
