from pathlib import Path

import torch
from lm_eval.api.model import LM

from src.checkpoint import load_checkpoint, model_state_from_checkpoint
from src.models.factory import build_model
from src.qa_protocol import MAX_NEW_TOKENS
from src.tokenizer import safe_decode, tokenizer_from_spec


class ScratchHarness(LM):
    def __init__(self, run_dir, mode="adapted", device="cpu", max_length=1024, checkpoint_file=None):
        super().__init__()
        folder = Path(run_dir) / "model"
        path = folder / ("initial_model.pt" if mode == "baseline" else "model.pt")
        if checkpoint_file is not None:
            path = Path(checkpoint_file)
        checkpoint = load_checkpoint(path, map_location="cpu")
        config = checkpoint["config"]
        self.model = build_model(config).to(device)
        self.model.load_state_dict(model_state_from_checkpoint(checkpoint))
        self.model.eval()
        self.tokenizer = tokenizer_from_spec(config["tokenizer"])
        self._device = torch.device(device)
        self.max_length = min(max_length, config["context_length"])
        self.config = config

    @property
    def tokenizer_name(self):
        return "scratch_" + self.config["tokenizer"].get("name", "bpe")

    def tok_encode(self, text, **kwargs):
        return self.tokenizer.encode_ordinary(text)

    @torch.inference_mode()
    def _score(self, context, continuation):
        total, greedy = 0.0, True
        prefix = list(context) or [self.tokenizer.eot_token]
        for offset in range(0, len(continuation), self.max_length):
            chunk = continuation[offset:offset + self.max_length]
            history = prefix[-(self.max_length - len(chunk) + 1):]
            inputs = torch.tensor([history + chunk[:-1]], dtype=torch.long, device=self.device)
            logits, _ = self.model(inputs)
            values = torch.log_softmax(logits[0, -len(chunk):].float(), dim=-1)
            targets = torch.tensor(chunk, device=self.device)
            total += values.gather(-1, targets[:, None]).sum().item()
            greedy = greedy and bool((values.argmax(-1) == targets).all().item())
            prefix.extend(chunk)
        return total, greedy

    def loglikelihood(self, requests):
        output = []
        for request in requests:
            context, continuation = request.args
            whitespace = len(context) - len(context.rstrip())
            if whitespace:
                continuation = context[-whitespace:] + continuation
                context = context[:-whitespace]
            before = self.tok_encode(context)
            whole = self.tok_encode(context + continuation)
            if whole[:len(before)] != before:
                raise ValueError("Context/continuation token boundary changed; use a whitespace-delimited task.")
            output.append(self._score(before, whole[len(before):]))
        return output

    def loglikelihood_rolling(self, requests):
        from lm_eval.utils import get_rolling_token_windows, make_disjoint_window

        output = []
        for request in requests:
            windows = get_rolling_token_windows(self.tok_encode(request.args[0]), self.tokenizer.eot_token,
                                                self.max_length, 1)
            output.append(sum(self._score(*make_disjoint_window(window))[0] for window in windows))
        return output

    @torch.inference_mode()
    def generate_until(self, requests):
        responses = []
        for request in requests:
            prompt, settings = request.args
            tokens = self.tok_encode(prompt)
            budget = MAX_NEW_TOKENS
            if settings.get('max_gen_toks', budget) != budget:
                raise ValueError('Financial QA requires a 48-token answer budget.')
            if len(tokens) + budget > self.max_length:
                raise ValueError("Scratch prompt exceeds context budget; use shorter shared test passages.")
            if settings.get("do_sample", False):
                raise ValueError("Scratch evaluation supports greedy decoding only.")
            generated = []
            stop = settings.get("until", ['\n'])
            if isinstance(stop, str):
                stop = [stop]
            stop = ['\n', *stop]
            text = ""
            for _ in range(budget):
                inputs = torch.tensor([tokens + generated], dtype=torch.long, device=self.device)
                logits, _ = self.model(inputs)
                token = int(logits[0, -1].argmax().item())
                if token == self.tokenizer.eot_token:
                    break
                generated.append(token)
                text = safe_decode(self.tokenizer, generated)
                if any(marker and marker in text for marker in stop):
                    break
            for marker in stop:
                if marker:
                    text = text.split(marker)[0]
            responses.append(text)
        return responses
