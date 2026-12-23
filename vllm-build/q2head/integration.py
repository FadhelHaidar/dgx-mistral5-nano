import json
import math
import os

import numpy as np
import torch

from .q2_head import Q2Head

AUDIT = int(os.environ.get('NEMO_Q2_AUDIT', '0'))
request_logs = 0


def eligible(params, lora, request_id):
    global request_logs
    if request_id.startswith(('_warmup_', '_context_warmup_', '_v2_mixed_warmup')):
        return False
    optional = ('logprobs', 'prompt_logprobs', 'prompt_logprob_token_ids',
                'logprob_token_ids', 'thinking_token_budget')
    modifiers = ('logit_bias', 'allowed_token_ids', 'bad_words', 'extra_args',
                 'watermarking', 'min_tokens', 'presence_penalty', 'frequency_penalty')
    safe = (params is not None and lora is None
            and (params.temperature == 0 or 0 < params.temperature <= 1 and params.min_p >= .005)
            and all(getattr(params, name, None) is None for name in optional)
            and not any(getattr(params, name, None) for name in modifiers)
            and params.repetition_penalty == 1)
    if AUDIT and params is not None and request_logs < 12:
        request_logs += 1
        print('Q2_REQUEST', safe, lora is not None, params.temperature, params.min_p,
              params.repetition_penalty,
              [name for name in optional if getattr(params, name, None) is not None],
              [name for name in modifiers if getattr(params, name, None)], flush=True)
    return safe


class DecodeHead:
    def __init__(self, runner):
        model = getattr(runner.model, 'language_model', runner.model)
        layer, processor = model.lm_head, model.logits_processor
        self.weight = layer.weight.t()
        self.scale = layer.weight_scale
        assert self.weight.shape == (262144, 3072) and self.weight.is_contiguous()
        assert self.weight.dtype == torch.float8_e4m3fn
        assert self.scale.numel() == 262144 and self.scale.is_contiguous()
        assert processor.org_vocab_size == 262144 and processor.scale == 1
        assert processor.soft_cap is None and not processor.logits_as_input
        assert processor.head_dtype in (None, torch.bfloat16, torch.float32) and layer.tp_size == 1, (processor.head_dtype, layer.tp_size)
        self.output_dtype = processor.head_dtype
        codes, scales = torch.load('/tuning/q2-head-g64-v1.pt', weights_only=True)
        assert codes.shape == (16384, 48, 64) and codes.dtype == torch.int32
        assert scales.shape == (16384, 48, 16, 2) and scales.dtype == torch.float16
        self.head = Q2Head(codes.to(self.weight.device), scales.to(self.weight.device))
        self.mask = runner.masked_token_ids
        self.mask_words = {}
        if self.mask is not None:
            for token in self.mask.tolist():
                word, bit = divmod(token, 32)
                self.mask_words[word] = self.mask_words.get(word, 0) | (1 << bit)
        self.audit = AUDIT
        self.margin = float(os.environ.get('NEMO_Q2_MARGIN', '10'))
        self.gaps, self.errors, self.ranks = [], [], []
        self.argmax_misses = self.set_misses = self.value_diffs = 0

    def mask_logits(self, logits, runner, batch, grammar):
        if self.mask is not None:
            logits.index_fill_(-1, self.mask, -torch.inf)
        if grammar is not None:
            runner.structured_outputs_worker.apply_grammar_bitmask(
                logits, batch, grammar.structured_output_request_ids, grammar.grammar_bitmask)

    def __call__(self, hidden, full_head, runner, batch, grammar):
        audit_complete = bool(self.audit and len(self.gaps) >= self.audit)
        if audit_complete and (self.argmax_misses or self.set_misses or self.value_diffs):
            return full_head(hidden)
        if grammar is not None:
            bitmask = grammar.grammar_bitmask
            if (bitmask == -1).all():
                grammar = None
            else:
                allowed = np.count_nonzero(bitmask, axis=1)
                if self.mask_words:
                    columns = list(self.mask_words)
                    words = bitmask[:, columns].view(np.uint32)
                    keep = ~np.asarray(list(self.mask_words.values()), dtype=np.uint32)
                    allowed -= ((words != 0) & ((words & keep) == 0)).sum(axis=1)
                if not allowed.all():
                    return full_head(hidden)
        approximate = self.head.screen(hidden)
        self.mask_logits(approximate, runner, batch, grammar)
        if not self.audit or audit_complete:
            return self.head(hidden, self.weight, self.scale, self.margin,
                             approximate=approximate).to(self.output_dtype or hidden.dtype)
        exact = full_head(hidden)
        self.mask_logits(exact, runner, batch, grammar)
        exact_float = exact.float()
        required = exact_float.isfinite() & (exact_float >= exact_float.amax(-1, keepdim=True) - (math.log(200) + .125))
        weakest = approximate.masked_fill(~required, torch.inf).amin(-1, keepdim=True)
        gap = approximate.amax(-1) - weakest.squeeze(-1)
        errors = (approximate - exact_float).abs().masked_fill(~required, 0).amax(-1)
        rescored = self.head(hidden, self.weight, self.scale, self.margin,
                             approximate=approximate).to(self.output_dtype or hidden.dtype)
        self.gaps.extend(gap.masked_fill(~required.any(-1), 0).tolist())
        self.errors.extend(errors.tolist())
        self.ranks.extend((approximate >= weakest).sum(-1).tolist())
        self.argmax_misses += (required.any(-1) & (exact.argmax(-1) != rescored.argmax(-1))).sum().item()
        self.set_misses += (required & ~rescored.isfinite()).any(-1).sum().item()
        self.value_diffs += (rescored.isfinite() & (rescored != exact)).sum().item()
        if len(self.gaps) == hidden.shape[0]:
            print('Q2_AUDIT_STARTED', hidden.shape[0], exact.dtype, rescored.dtype, flush=True)
        if len(self.gaps) >= self.audit:
            gaps = sorted(self.gaps)
            errors = sorted(self.errors)
            print('Q2_AUDIT ' + json.dumps(dict(
                positions=len(gaps), margin=self.margin, argmax_misses=self.argmax_misses,
                min_p_position_misses=self.set_misses, rescore_value_diffs=self.value_diffs,
                margin_p99=gaps[int(.99 * (len(gaps) - 1))], margin_max=gaps[-1],
                rank_max=max(self.ranks),
                required_token_error_p99=errors[int(.99 * (len(errors) - 1))],
                required_token_error_max=errors[-1])), flush=True)
        return exact


def sample(runner, hidden, batch, grammar):
    full_head = runner.model_state.compute_sample_logits
    modes = getattr(runner, '_q2_safe_slots', {})
    safe = (not batch.has_prefill and 1 <= hidden.shape[0] <= 8
            and batch.num_reqs and all(modes.get(slot, False) for slot in batch.idx_mapping_np))
    if AUDIT and request_logs and getattr(runner, '_q2_gate_logs', 0) < 12:
        runner._q2_gate_logs = getattr(runner, '_q2_gate_logs', 0) + 1
        print('Q2_GATE', safe, grammar is not None, batch.has_prefill, hidden.shape[0],
              batch.num_reqs, [modes.get(slot) for slot in batch.idx_mapping_np], flush=True)
    if not safe:
        return full_head(hidden)
    if not hasattr(runner, '_q2_decode_head'):
        runner._q2_decode_head = DecodeHead(runner)
    return runner._q2_decode_head(hidden, full_head, runner, batch, grammar)
