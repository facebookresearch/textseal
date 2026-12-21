# Copyright (c) Meta Platforms, Inc. and affiliates.

from dataclasses import replace

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache

from textseal.watermarking.config import WatermarkConfig
from textseal.watermarking.core import (
    SYNTHID_ROUND_STRIDE,
    copula_clocks,
    fast_prf_dual,
    prf_dual,
    race,
    score_all_next_tokens,
    score_listed_tokens,
    synthid_official_g_values,
)
from textseal.watermarking.detector import build_detector
from textseal.watermarking.textgrain import TextGrainConfig, textgrain_law


def topp_law(logits: torch.Tensor, temperature: float, top_p: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Temperature + top-p law, as WmGenerator.sample_next: full-vocab law (b, V), sorted probs (b, V), sorted ids (b, V)."""
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    mask = torch.cumsum(probs_sort, dim=-1) - probs_sort > top_p
    probs_sort[mask] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    return torch.zeros_like(probs).scatter_(1, probs_idx, probs_sort), probs_sort, probs_idx


def _make_cache(model: PreTrainedModel) -> DynamicCache:
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    if model_type.startswith("qwen3_5"):
        try:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

            return Qwen3_5DynamicCache(model.config)
        except (ImportError, Exception):
            pass
    try:
        # transformers >= 5 builds per-layer caches (e.g. linear-attention layers of hybrid models) from the config.
        return DynamicCache(config=model.config)
    except TypeError:
        return DynamicCache()

class WmGenerator():
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        # model config
        self.tokenizer = tokenizer
        self.model = model
        # Multimodal configs (e.g. Qwen3.5) keep these fields in the text config.
        text_config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        self.max_seq_len = (
            getattr(model.config, "max_sequence_length", None)
            or getattr(model.config, "max_position_embeddings", None)
            or getattr(text_config, "max_position_embeddings", None)
            or 4096
        )
            
        # Handle EOS tokens generically
        self.eos_id = self._get_eos_tokens()
        
        # Handle pad token
        pad_token_id = getattr(model.config, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(text_config, "pad_token_id", None)
        if pad_token_id is not None:
            self.pad_id = pad_token_id
        elif self.eos_id is not None:
            # Use first EOS token as pad token if no pad token is set
            self.pad_id = self.eos_id[0] if isinstance(self.eos_id, list) else self.eos_id
        else:
            # No pad token or EOS token available, use 0 as fallback
            self.pad_id = 0

        # watermark config
        self.wm_args = wm_args
        self.ngram = self.wm_args.ngram
        self.secret_key = self.wm_args.secret_key
    
    def use_key_a(self, bsz: int, device=None) -> torch.BoolTensor:
        """Per-row key routing: True (key A) with probability mixing_alpha, else key B."""
        return torch.rand(bsz, device=device) < self.wm_args.mixing_alpha

    def _get_eos_tokens(self) -> int | list[int]:
        """Get EOS tokens from HuggingFace model/tokenizer."""
        # For HuggingFace models, just use the tokenizer's EOS token
        if hasattr(self.model.config, 'eos_token_id') and self.model.config.eos_token_id is not None:
            if "gemma" in self.model.config._name_or_path.lower():
                # for gemma models, we need to also add tokenizer.convert_tokens_to_ids("<end_of_turn>"). First check if its eos_token_id is a list...
                if isinstance(self.model.config.eos_token_id, list):
                    # add <end_of_turn> variants
                    end_of_turn_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
                    if end_of_turn_id not in self.model.config.eos_token_id:
                        self.model.config.eos_token_id.append(end_of_turn_id)
                else:
                    self.model.config.eos_token_id = [self.model.config.eos_token_id, self.tokenizer.convert_tokens_to_ids("<end_of_turn>")]
            return self.model.config.eos_token_id
        eos = set()
        text_config = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else None
        generation_config = getattr(self.model, "generation_config", None)
        for src in (getattr(text_config, "eos_token_id", None), getattr(generation_config, "eos_token_id", None)):
            if src is not None:
                eos |= set(src if isinstance(src, (list, tuple)) else [src])
        if eos:
            return sorted(eos)
        print("No EOS token found, defaulting to None")
        return None

    def _encode_prompts(self, prompts: list[str]) -> list[list[int]]:
        """Encode prompts using HuggingFace tokenizer."""
        return [self.tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    
    def _get_vocab_size(self) -> int:
        """Get vocabulary size from HuggingFace model."""
        return getattr(self.model.config, "vocab_size", None) or self.model.config.get_text_config().vocab_size

    @torch.no_grad()
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        max_gen_len: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
        reasoning_end_token_ids: list[int] = None,
        max_reasoning_tokens: int = 0,
        answer_prefill_ids: list[int] = None,
        return_ids: bool = False,
    ) -> list[str] | list[list[int]]:
        """
        Generate text from prompts. 
        Adapted from https://github.com/facebookresearch/llama/
        
        Args:
            prompts: Strings, or already tokenized prompts (lists of token ids).
            reasoning_end_token_ids: Token IDs for the reasoning end marker (e.g. </think>).
                When set with max_reasoning_tokens > 0, forces reasoning to stop.
            max_reasoning_tokens: Max tokens before forcing reasoning_end_token_ids (0 = unlimited).
            answer_prefill_ids: Token IDs to force-inject after reasoning ends (start of answer).
            return_ids: Return the generated token ids (EOS excluded) instead of decoded strings.
        """
        
        bsz = len(prompts)
        # Generic tokenizer encoding
        prompt_tokens = [list(p) for p in prompts] if prompts and not isinstance(prompts[0], str) else self._encode_prompts(prompts)
        self._seen: list[set] = [set() for _ in prompt_tokens]
        min_prompt_size = min([len(t) for t in prompt_tokens])
        max_prompt_size = max([len(t) for t in prompt_tokens])
        total_len = min(self.max_seq_len, max_gen_len + max_prompt_size)

        tokens = torch.full((bsz, total_len), self.pad_id).long()
        for k, t in enumerate(prompt_tokens):
            tokens[k, : len(t)] = torch.tensor(t).long()
        tokens = tokens.to(self.model.device)
        input_text_mask = torch.zeros_like(tokens, dtype=torch.bool)
        for k, t in enumerate(prompt_tokens):
            input_text_mask[k, : len(t)] = True

        prompt_lens = torch.tensor([len(t) for t in prompt_tokens], device=tokens.device)
        start_pos = min_prompt_size
        prev_pos = 0
        past_key_values = _make_cache(self.model)
        if self.eos_id is None:
            eos_ids = []
        else:
            eos_ids = self.eos_id if isinstance(self.eos_id, list) else [self.eos_id]
        eos_reached = torch.zeros(bsz, dtype=torch.bool, device=tokens.device)
        
        # Reasoning limit tracking: force end_token after max_reasoning_tokens.
        force_reasoning_end = (reasoning_end_token_ids is not None and max_reasoning_tokens > 0)
        prefill_ids = answer_prefill_ids or []
        if force_reasoning_end:
            reasoning_ended = torch.zeros(bsz, dtype=torch.bool, device=tokens.device)
            end_ids = reasoning_end_token_ids
            end_len = len(end_ids)
            # Track forced-inject queue per sequence.
            inject_queue: list[list[int]] = [[] for _ in range(bsz)]
        
        for cur_pos in range(start_pos, total_len):
            outputs = self.model.forward(
                tokens[:, prev_pos:cur_pos], use_cache=True, past_key_values=past_key_values
            )
            past_key_values = outputs.past_key_values
            raw_logits = outputs.logits[:, -1, :]
            generating = ~input_text_mask[:, cur_pos] & ~eos_reached
            # Leave the first `ngram` generated tokens unwatermarked (their windows overlap the prompt and are unscored).
            if self.wm_args.watermark_type != "none" and self.ngram > 0:
                in_buffer = generating & ((cur_pos - prompt_lens) < self.ngram)
            else:
                in_buffer = torch.zeros(bsz, dtype=torch.bool, device=tokens.device)
            free = None
            if bool(in_buffer.any()):
                if temperature > 0:
                    free = torch.multinomial(topp_law(raw_logits, temperature, top_p)[0], 1).squeeze(1)
                else:
                    free = torch.argmax(raw_logits, dim=-1)
            need_wm = generating & ~in_buffer
            self._rows = need_wm.tolist()
            if bool(need_wm.any()):
                ngram_tokens = tokens[:, max(0, cur_pos - self.ngram) : cur_pos]
                next_toks = self.sample_next(raw_logits, ngram_tokens, temperature, top_p)
                if self.wm_args.repeated_windows == "skip" and temperature > 0:
                    next_toks = self._sample_repeated_freely(next_toks, ngram_tokens, raw_logits, temperature, top_p)
                if free is not None:
                    next_toks = torch.where(in_buffer, free, next_toks)
            elif free is not None:
                next_toks = free
            else:
                next_toks = torch.zeros(bsz, dtype=torch.long, device=tokens.device)
            
            if force_reasoning_end:
                for ii in range(bsz):
                    if reasoning_ended[ii] or eos_reached[ii]:
                        continue
                    # Check if inject queue has tokens to force.
                    if inject_queue[ii]:
                        next_toks[ii] = inject_queue[ii].pop(0)
                        if not inject_queue[ii]:
                            reasoning_ended[ii] = True
                        continue
                    # Check if model naturally produced end token.
                    if end_len > 0 and cur_pos - start_pos >= end_len - 1:
                        recent = tokens[ii, cur_pos - end_len + 1:cur_pos].tolist() + [next_toks[ii].item()]
                        if recent == end_ids:
                            # Inject answer prefill after natural end token.
                            if prefill_ids:
                                inject_queue[ii] = list(prefill_ids)
                            else:
                                reasoning_ended[ii] = True
                            continue
                    # Check if max reasoning tokens reached.
                    gen_count = cur_pos - len(prompt_tokens[ii]) + 1
                    if gen_count >= max_reasoning_tokens:
                        # Force-inject end token sequence + answer prefill.
                        inject_queue[ii] = list(end_ids) + list(prefill_ids)
                        next_toks[ii] = inject_queue[ii].pop(0)
                        if not inject_queue[ii]:
                            reasoning_ended[ii] = True
            
            tokens[:, cur_pos] = torch.where(input_text_mask[:, cur_pos], tokens[:, cur_pos], next_toks)
            prev_pos = cur_pos
            
            # Early stopping: check if all sequences have generated EOS
            for eos_id in eos_ids:
                eos_reached |= (next_toks == eos_id) & ~input_text_mask[:, cur_pos]  # ignore samples overwritten by the prompt
            if eos_reached.all():
                break
        decoded = []

        for i, t in enumerate(tokens.tolist()):
            gen_start = len(prompt_tokens[i])
            # cut from start to max_gen_len
            t = t[gen_start: gen_start + max_gen_len]
            # cut to eos tok if any
            try:
                eos_positions = [t.index(eos) for eos in eos_ids if eos in t]
                if eos_positions:
                    t = t[:min(eos_positions)]
            except ValueError:
                pass
            decoded.append(t if return_ids else self.tokenizer.decode(t))

        return decoded

    def _sample_repeated_freely(self, next_toks, ngram_tokens, logits, temperature: float, top_p: float) -> torch.LongTensor:
        """Rows whose window already occurred in their answer get a draw from the model without watermark."""
        windows = [tuple(w) for w in ngram_tokens.tolist()]
        repeated = torch.zeros(len(windows), dtype=torch.bool, device=next_toks.device)
        for ii, generating in enumerate(self._rows):
            if generating:
                repeated[ii] = windows[ii] in self._seen[ii]
                self._seen[ii].add(windows[ii])
        if bool(repeated.any()):
            law = topp_law(logits, temperature, top_p)[0]
            next_toks = torch.where(repeated, torch.multinomial(law, 1).squeeze(1), next_toks)
        return next_toks
    
    def sample_next(
        self,
        logits: torch.FloatTensor, # (bsz, vocab_size): logits for last token
        ngram_tokens: torch.LongTensor, # (bsz, ngram): tokens to consider when seeding
        temperature: float = 0.8, # temperature for sampling
        top_p: float = 0.95, # top p for sampling
    ) -> torch.LongTensor:
        """ Vanilla sampling with temperature and top p."""
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            mask = probs_sum - probs_sort > top_p
            probs_sort[mask] = 0.0
            probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
            next_token = torch.multinomial(probs_sort, num_samples=1) # next token (int), in space ordered by probs
            next_token = torch.gather(probs_idx, -1, next_token) # next token (int), in vocab space
        else:
            next_token = torch.argmax(logits, dim=-1)
        next_token = next_token.reshape(-1)
        return next_token


class GumbelmaxGenerator(WmGenerator):
    """ Generate text using Aaronson's watermarking method. """
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        super().__init__(model, tokenizer, wm_args)

    def sample_next(
        self,
        logits: torch.FloatTensor, # (bsz, vocab_size): logits for last token
        ngram_tokens: torch.LongTensor, # (bsz, ngram): tokens to consider when seeding
        temperature: float = 0.8, # temperature for sampling
        top_p: float = 0.95, # top p for sampling
    ) -> torch.LongTensor:
        """
        From ngram tokens, select the next token based on the following:
        - hash the ngram tokens and the secret key
        - use the hash to generate V random number r between [0,1]
        - select argmax ( r^(1/p) )
        """
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            mask = probs_sum - probs_sort > top_p
            probs_sort[mask] = 0.0
            probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
            
            bsz, vocab_size = ngram_tokens.shape[0], logits.shape[-1]
            # Get uniform random scores for all tokens
            uniform_scores = score_all_next_tokens(ngram_tokens, self.wm_args, vocab_size)  # (bsz, vocab_size)
            # Reorder uniform scores according to probability sorting
            batch_indices = torch.arange(bsz, device=probs_idx.device).unsqueeze(1)
            rs_sorted = uniform_scores[batch_indices, probs_idx]  # reorder according to prob sorting
            # Select argmax ( r^(1/p) )
            probs_sort = torch.pow(rs_sorted, 1/probs_sort)
            next_token = torch.argmax(probs_sort, dim=-1, keepdim=True)
            next_token = torch.gather(probs_idx, -1, next_token)
        else:
            next_token = torch.argmax(logits, dim=-1)
        next_token = next_token.reshape(-1)
        return next_token


class GreenlistGenerator(WmGenerator):
    """ Generate text using any model and Green-list/Red-list watermarking method. """
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        super().__init__(model, tokenizer, wm_args)
        self.delta = self.wm_args.delta
        self.after_topp = self.wm_args.after_topp

    def sample_next(
        self,
        logits: torch.FloatTensor, # (bsz, vocab_size): logits for last token
        ngram_tokens: torch.LongTensor, # (bsz, ngram): tokens to consider when seeding
        temperature: float = 0.8, # temperature for sampling
        top_p: float = 0.95, # top p for sampling
        return_probs: bool = False,
    ) -> torch.LongTensor:
        """
        From ngram tokens, select the next token based on the following:
        - hash the ngram tokens and get a seed
        - use the seed to partition the vocabulary into greenlist (gamma*V words) and blacklist 
        - add delta to greenlist words' logits
        """
        if not self.after_topp:
            logits = self.logits_processor(logits, ngram_tokens)
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            mask = probs_sum - probs_sort > top_p
            probs_sort[mask] = 0.0
            if self.after_topp:
                bsz, vocab_size = logits.shape
                green_scores = self.green_scores(ngram_tokens, vocab_size)
                # Reorder green scores to match probability sorting
                batch_indices = torch.arange(bsz, device=probs_idx.device).unsqueeze(1)
                green_scores_sorted = green_scores[batch_indices, probs_idx]  # (bsz, vocab_size)
                multiplier = torch.exp(self.delta * green_scores_sorted)
                probs_sort = probs_sort * multiplier
            probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
            next_token = torch.multinomial(probs_sort, num_samples=1) # next token (int), in space ordered by probs
            next_token = torch.gather(probs_idx, -1, next_token) # next token (int), in vocab space
            # return the full probability distribution in vocab space
            if return_probs:
                sampled_probs = torch.zeros_like(probs, dtype=probs_sort.dtype).scatter_(1, probs_idx, probs_sort)
                next_token = next_token.reshape(-1)
                return next_token, sampled_probs
        else:
            next_token = torch.argmax(logits, dim=-1)
            if return_probs:
                raise NotImplementedError("return_probs=True not implemented for argmax sampling")
        next_token = next_token.reshape(-1)
        return next_token

    def logits_processor(self, logits, ngram_tokens):
        """Process logits to mask out words in greenlist."""
        bsz, vocab_size = logits.shape
        scores = self.green_scores(ngram_tokens, vocab_size)
        bias = scores * self.delta
        logits += bias
        return logits

    def green_scores(self, ngram_tokens, vocab_size):
        """Greenlist of key A, or with key_routing of key A/B per row as in TextSealGenerator."""
        scores = score_all_next_tokens(ngram_tokens, self.wm_args, vocab_size)
        if self.wm_args.key_routing:
            scores_b = score_all_next_tokens(ngram_tokens, replace(self.wm_args, secret_key=self.wm_args.key_b), vocab_size)
            scores = torch.where(self.use_key_a(scores.shape[0], scores.device).unsqueeze(1), scores, scores_b)
        return scores


class MorphMarkGenerator(WmGenerator):
    """ 
    Generate text using MorphMark: Flexible Adaptive Watermarking.
    Paper: https://arxiv.org/abs/2505.11541v2
    
    Implements the adaptive strength mechanism:
    r = exp(k * P_G) - 1  (if P_G > p_0)
    """
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        super().__init__(model, tokenizer, wm_args)
        # Default values: k_morphmark=1.30, p_0=0.15, gamma=0.5
        self.k_morphmark = getattr(wm_args, 'k_morphmark', 1.30) 
        self.p_0 = getattr(wm_args, 'p_0', 0.15)
        self.gamma = getattr(wm_args, 'gamma', 0.5)

    def sample_next(
        self,
        logits: torch.FloatTensor,
        ngram_tokens: torch.LongTensor,
        temperature: float = 0.8,
        top_p: float = 0.95,
        return_probs: bool = False,
    ) -> torch.LongTensor:
        """
        MorphMark sampling with adaptive watermark strength based on green mass.
        """
        eps = 1e-6
        bsz, vocab_size = logits.shape

        if temperature == 0.0:
            next_token = torch.argmax(logits, dim=-1)
            if return_probs:
                raise NotImplementedError("return_probs=True not implemented for argmax sampling")
            return next_token.reshape(-1)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)

        # Identify green list and calculate P_G
        green_mask = score_all_next_tokens(ngram_tokens, self.wm_args, vocab_size).bool()

        P_G = (probs * green_mask.float()).sum(dim=-1, keepdim=True) # b 1
        # P_G = torch.clamp(P_G, min=1e-6, max=1.0 - 1e-6)

        # Calculate adaptive strength r
        r = self.k_morphmark * P_G
        # r = torch.exp(self.k_morphmark * P_G) - 1.0
        r = torch.where(P_G > self.p_0, r, torch.tensor(eps, device=probs.device))
        r = torch.clamp(r, max=1-eps)

        # Update probability vector
        green_factor = 1.0 + (r * (1.0 - P_G) / P_G)
        red_factor = 1.0 - r

        green_factor = green_factor.expand_as(probs)
        red_factor = red_factor.expand_as(probs)
        
        modifiers = torch.where(green_mask, green_factor, red_factor)
        wm_probs = probs * modifiers
        wm_probs = wm_probs / wm_probs.sum(dim=-1, keepdim=True)

        # Sample with top-p
        if top_p < 1.0:
            probs_sort, probs_idx = torch.sort(wm_probs, dim=-1, descending=True)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            
            mask = probs_sum - probs_sort > top_p
            probs_sort[mask] = 0.0
            
            probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
            
            next_token = torch.multinomial(probs_sort, num_samples=1)
            next_token = torch.gather(probs_idx, -1, next_token)
            
            if return_probs:
                # Return the full probability distribution in vocab space
                sampled_probs = torch.zeros_like(wm_probs, dtype=probs_sort.dtype).scatter_(1, probs_idx, probs_sort)
                next_token = next_token.reshape(-1)
                return next_token, sampled_probs
        else:
            next_token = torch.multinomial(wm_probs, num_samples=1)
            if return_probs:
                next_token = next_token.reshape(-1)
                return next_token, wm_probs

        return next_token.reshape(-1)


class DipmarkGenerator(WmGenerator):
    """ https://arxiv.org/abs/2310.07710 """
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        super().__init__(model, tokenizer, wm_args)
        self.alpha = self.wm_args.alpha

    def dip_reweight_probs(self, probs: torch.FloatTensor, perm) -> torch.FloatTensor:
        """
        DiP alpha-reweighting (Wu et al., 2023, https://arxiv.org/abs/2310.07710): in the keyed order perm, the
        cumulative probability F becomes max(F - alpha, 0) + max(F - (1 - alpha), 0), so each token keeps its mass
        above alpha plus its mass above 1 - alpha.
        """
        s_probs = torch.gather(probs, -1, perm)  # probabilities in the keyed order
        cdf = torch.cumsum(s_probs, dim=-1)
        prev_cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf[..., :-1]], dim=-1)

        def reweighted_cdf(c):
            return (c - self.alpha).clamp_min(0) + (c - (1 - self.alpha)).clamp_min(0)

        s_shift_probs = (reweighted_cdf(cdf) - reweighted_cdf(prev_cdf)).clamp_min(0)
        s_shift_probs = s_shift_probs / (s_shift_probs.sum(dim=-1, keepdim=True) + 1e-12)
        return torch.gather(s_shift_probs, -1, torch.argsort(perm, dim=-1))

    def sample_next(
        self,
        logits: torch.FloatTensor, # (bsz, vocab_size): logits for last token
        ngram_tokens: torch.LongTensor, # (bsz, ngram): tokens to consider when seeding
        temperature: float = 0.8, # temperature for sampling
        top_p: float = 0.95, # top p for sampling
        return_probs: bool = False,
    ) -> torch.LongTensor:
        """
        From ngram tokens, select the next token based on the following:
        - hash the ngram tokens and the secret key
        - use the hash to generate green/red tokens
        - reweight probabilities depending on cumulative distribution
        """
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            mask = probs_sum - probs_sort > top_p
            probs_sort[mask] = 0.0
            probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
            
            bsz, vocab_size = ngram_tokens.shape[0], logits.shape[-1]
            # Get uniform random scores for all tokens
            uniform_scores = score_all_next_tokens(ngram_tokens, self.wm_args, vocab_size)  # (bsz, vocab_size)
            # Reorder uniform scores according to probability sorting to align the scores to the good tokens
            rs_sorted = uniform_scores[
                torch.arange(bsz, device=probs_idx.device).unsqueeze(1), probs_idx
            ]  # reorder according to prob sorting
            # Permutation for reweighting, descending order: high rs first (r < γ means green)
            perm = torch.argsort(rs_sorted, dim=-1, descending=True) # (bsz, vocab_size)
            # Reweight logits according to DiP
            probs_sort = self.dip_reweight_probs(probs_sort, perm)
            # Select 
            next_token = torch.multinomial(probs_sort, num_samples=1) # next token (int), in space ordered by probs
            next_token = torch.gather(probs_idx, -1, next_token) # next token (int), in vocab space
            if return_probs:
                sampled_probs = torch.zeros_like(probs, dtype=probs_sort.dtype).scatter_(1, probs_idx, probs_sort)
                next_token = next_token.reshape(-1)
                return next_token, sampled_probs
        else:
            next_token = torch.argmax(logits, dim=-1)
            if return_probs:
                raise NotImplementedError("return_probs=True not implemented for argmax sampling")
        next_token = next_token.reshape(-1)
        return next_token


class SynthidGenerator(WmGenerator):
    """ See https://github/google-deepmind/synthid-text and associated paper. """
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        super().__init__(model, tokenizer, wm_args)
        self.depth = self.wm_args.depth

    def g_values(
        self,
        ngram_tokens: torch.LongTensor, # (bsz, ngram): tokens to consider when seeding
        listed_tokens: torch.LongTensor, # (bsz, num_tokens): tokens to score   
        depth: int,
    ) -> list[torch.FloatTensor]:
        """
        Generate g-values for all tokens based on SynthID tournament logic.
        Args:
            ngram_tokens: Tokens to consider when seeding (bsz, ngram).
            wm_args: Watermark arguments.
            listed_tokens: Tokens to score (bsz, num_tokens).
            depth: Depth of the tournament.
        Returns:
            g-values: A tensor of shape (bsz, num_tokens, depth), padded with zeros.
        """
        bsz, num_tokens = listed_tokens.shape
        g_values = torch.zeros(bsz, num_tokens, depth, device=listed_tokens.device)
        valid_mask = listed_tokens >= 0
        if not valid_mask.any():
            return g_values
        # One batched call per round (and per key with key_routing); padding (-1) is scored as 0 and masked out.
        safe_tokens = torch.where(valid_mask, listed_tokens, torch.zeros_like(listed_tokens))
        rows_a = torch.ones(bsz, dtype=torch.bool, device=listed_tokens.device)
        if self.wm_args.key_routing:  # key A/B per row as in TextSealGenerator
            rows_a = self.use_key_a(bsz, listed_tokens.device)
        for key, rows in ((self.wm_args.secret_key, rows_a), (self.wm_args.key_b, ~rows_a)):
            if not rows.any():
                continue
            if self.wm_args.synthid_hash == "official":
                g_values[rows] = synthid_official_g_values(ngram_tokens[rows], safe_tokens[rows], key, depth) * valid_mask[rows].unsqueeze(-1)
                continue
            wm_args_key = replace(self.wm_args, secret_key=key)
            for dd in range(depth):
                scores = score_listed_tokens(ngram_tokens[rows], wm_args_key, safe_tokens[rows] + SYNTHID_ROUND_STRIDE * dd)
                g_values[rows, :, dd] = scores * valid_mask[rows]
        return g_values

    @staticmethod
    def update_probs(
        probs: torch.FloatTensor, 
        g_values: torch.FloatTensor,
        num_leaves: int = 2,
    ) -> torch.FloatTensor:
        """
        Updates probabilities based on g-values using the SynthID tournament logic.
        Operates in probability space and iterates over the depth.
        Args:
            probs: Probabilities of tokens (bsz, num_tokens).
            g_values: G-values (0 or 1) for the same tokens (bsz, num_tokens, depth).
            num_leaves: Number of leaves in the tournament (default: 2).
        Returns:
            Updated probabilities (bsz, num_tokens).
        """
        depth = g_values.shape[-1]
        # Iteratively apply the update rule for each tournament layer
        for ii in range(depth):
            # Get g-values for the current layer
            g_values_at_depth = g_values[:, :, ii] # b n d -> b n
            # Calculate the total probability mass of "green" tokens (g_value=1)
            g_mass_at_depth = (g_values_at_depth * probs).sum(axis=1, keepdims=True) # b n -> b 1
            # Update probs according to previous proba distribution
            coeff_not_in_g = (1 - g_mass_at_depth) ** (num_leaves - 1)
            coeff_in_g = (1 - (1 - g_mass_at_depth) ** (num_leaves)) / g_mass_at_depth
            coeffs = torch.where(
                torch.logical_and(g_values_at_depth == 1, probs > 0),
                coeff_in_g,
                coeff_not_in_g,
            )
            probs = probs * coeffs
        return probs.clamp(min=0.0)

    def sample_next(
        self,
        logits: torch.FloatTensor, # (bsz, vocab_size): logits for last token
        ngram_tokens: torch.LongTensor, # (bsz, ngram): tokens to consider when seeding
        temperature: float = 0.8, # temperature for sampling
        top_p: float = 0.95, # top p for sampling
        return_probs: bool = False,
    ) -> torch.LongTensor | tuple[torch.LongTensor, torch.FloatTensor]:
        """
        From ngram tokens, select the next token based on the following:
        - score all tokens after topp to get their g-values
        - reweight probabilities by simulating tournament
        - sample from reweighted probabilities
        """
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            mask = probs_sum - probs_sort > top_p
            probs_sort[mask] = 0.0
            probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
            # get number of tokens remaining after top-p, and max in the batch
            valid_counts = (probs_sort > 0).sum(dim=-1)
            max_tokens = int(valid_counts.max().item()) if valid_counts.numel() > 0 else 0
            # trim to reduce computation, and 
            trimmed_probs_sort = probs_sort[:, :max_tokens]
            trimmed_idx = probs_idx[:, :max_tokens]
            # create a batch of tokens that should be scored, padded with -1
            pad_mask = (
                torch.arange(max_tokens, device=trimmed_probs_sort.device)
                .unsqueeze(0)
                < valid_counts.unsqueeze(1)
            )
            trimmed_probs_sort = trimmed_probs_sort * pad_mask.to(trimmed_probs_sort.dtype)
            listed_tokens = torch.full_like(trimmed_idx, -1)
            listed_tokens[pad_mask] = trimmed_idx[pad_mask]
            # compute g-values and update probs
            g_vals_sort = self.g_values(ngram_tokens, listed_tokens, self.depth)
            g_vals_sort = g_vals_sort * pad_mask.unsqueeze(-1)
            updated_probs_sort = self.update_probs(trimmed_probs_sort, g_vals_sort)
            updated_probs_sort = updated_probs_sort / (updated_probs_sort.sum(dim=-1, keepdim=True) + 1e-9)
            # Select 
            next_token = torch.multinomial(updated_probs_sort, num_samples=1) # next token (int), in space ordered by probs
            next_token = torch.gather(probs_idx, -1, next_token) # next token (int), in vocab space
            if return_probs:
                sampled_probs = torch.zeros_like(probs, dtype=updated_probs_sort.dtype)
                sampled_probs.scatter_(1, trimmed_idx, updated_probs_sort)
                next_token = next_token.reshape(-1)
                return next_token, sampled_probs
        else:
            next_token = torch.argmax(logits, dim=-1)
            if return_probs:
                raise NotImplementedError("return_probs=True not implemented for argmax sampling")
        next_token = next_token.reshape(-1)
        return next_token

class WaterMaxGenerator(WmGenerator):
    """
    WaterMax watermarking method.
    
    Algorithm:
    1. Generate m drafts of L tokens each from the LLM distribution (after temp/top-p, no watermark)
    2. For each draft, compute the watermark score when added to the context
    3. Select the draft with the highest watermark score (or lowest p-value)
    4. Add the selected draft to context and repeat until EOS
    
    The underlying watermark type (Greenlist, Gumbel, SynthID, etc.) is specified
    by wm_args.base_watermark and is used for scoring during generation and detection.
    """
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        super().__init__(model, tokenizer, wm_args)
        self.chunk_size = wm_args.chunk_size  # L
        self.num_drafts = wm_args.num_drafts  # m
        self.scoring_method = wm_args.scoring_method  # v1, v2, or none
        self.base_watermark = wm_args.base_watermark  # Underlying watermark type
        
        # Create a detector for the base watermark type
        # This will be used for scoring drafts
        base_wm_args = replace(wm_args, watermark_type=self.base_watermark)
        self.detector = build_detector(tokenizer, base_wm_args, model)
        
    def _compute_draft_score(
        self,
        context_tokens: list[int],
        draft_tokens: list[int],
    ) -> float:
        """
        Compute the watermark p-value for context + draft using the base detector.
        Uses the scoring_method to handle unique watermark windows.
        
        Args:
            context_tokens: List of token IDs in the context
            draft_tokens: List of token IDs in the draft
            
        Returns:
            Watermark p-value (lower = more watermarked)
        """
        combined = context_tokens + draft_tokens
        score = 0.0
        ntoks_scored = 0
        seen_ntuples = set()
        
        # Start scoring at the first token with a full window (as the detectors)
        start_pos = self.ngram
        
        for cur_pos in range(start_pos, len(combined)):
            ngram_tokens = combined[cur_pos - self.ngram:cur_pos]
            
            # Apply scoring method to handle uniqueness
            if self.scoring_method == 'v1':
                # Only score if watermark window is unique
                tup_for_unique = tuple(ngram_tokens)
                if tup_for_unique in seen_ntuples:
                    continue
                seen_ntuples.add(tup_for_unique)
            elif self.scoring_method == 'v2':
                # Only score if watermark window + token is unique
                tup_for_unique = tuple(ngram_tokens + [combined[cur_pos]])
                if tup_for_unique in seen_ntuples:
                    continue
                seen_ntuples.add(tup_for_unique)
            # For 'none', score all tokens
            
            # Compute score for this token using the base detector
            token_score = self.detector.score_tok(ngram_tokens, combined[cur_pos])
            score += token_score
            ntoks_scored += 1
        
        # Convert score to p-value (lower is better)
        if ntoks_scored > 0:
            pvalue = self.detector.get_pvalue(score, ntoks_scored, eps=1e-200)
        else:
            pvalue = 1.0  # No tokens scored, worst p-value
            
        return pvalue

    @torch.no_grad()
    def generate(
        self,
        prompts: list[str],
        max_gen_len: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> list[str]:
        """
        Generate text using WaterMax method.
        For each chunk, generate m drafts and select the one with highest watermark score.
        """
        bsz = len(prompts)
        
        # Encode prompts
        prompt_tokens = self._encode_prompts(prompts)
        min_prompt_size = min([len(t) for t in prompt_tokens])
        max_prompt_size = max([len(t) for t in prompt_tokens])
        total_len = min(self.max_seq_len, max_gen_len + max_prompt_size)
        
        # Initialize token buffer
        tokens = torch.full((bsz, total_len), self.pad_id).long()
        for k, t in enumerate(prompt_tokens):
            tokens[k, : len(t)] = torch.tensor(t).long()
        tokens = tokens.to(self.model.device)
        input_text_mask = tokens != self.pad_id
        
        # Track which sequences have finished (seen EOS)
        finished = torch.zeros(bsz, dtype=torch.bool, device=self.model.device)
        
        # EOS token handling
        if self.eos_id is None:
            eos_ids = []
        else:
            eos_ids = self.eos_id if isinstance(self.eos_id, list) else [self.eos_id]
        
        cur_pos = min_prompt_size
        prev_pos = 0
        
        while cur_pos < total_len:
            # Determine chunk size (may be smaller at the end)
            chunk_len = min(self.chunk_size, total_len - cur_pos)
            
            # For each sequence in the batch
            for batch_idx in range(bsz):
                if finished[batch_idx]:
                    continue
                
                # Get context tokens for this sequence
                context_tokens = tokens[batch_idx, :cur_pos].tolist()
                
                # Generate m drafts IN PARALLEL
                # Create batch of m copies of the context
                draft_contexts = torch.tensor([context_tokens] * self.num_drafts, device=self.model.device)  # (m, cur_pos)
                draft_tokens_list = [[] for _ in range(self.num_drafts)]
                draft_finished_flags = torch.zeros(self.num_drafts, dtype=torch.bool, device=self.model.device)
                
                # Generate chunk_len tokens for all drafts in parallel
                prev_pos = 0
                for tok_idx in range(chunk_len):
                    # Get logits for all drafts
                    outputs = self.model.forward(
                        draft_contexts[:, prev_pos:],
                        use_cache=True,
                        past_key_values=outputs.past_key_values if prev_pos > 0 else None
                    )
                    logits = outputs.logits[:, -1, :]  # (m, vocab_size)
                    
                    # Sample WITHOUT watermark (vanilla temp/top-p) for all drafts
                    ngram_tokens = draft_contexts[:, -self.ngram:]  # (m, ngram)
                    next_toks = super().sample_next(logits, ngram_tokens, temperature, top_p)  # (m,)
                    
                    # Update each draft's tokens
                    for draft_idx in range(self.num_drafts):
                        if not draft_finished_flags[draft_idx]:
                            next_tok_id = next_toks[draft_idx].item()
                            draft_tokens_list[draft_idx].append(next_tok_id)
                            
                            # Check for EOS
                            if next_tok_id in eos_ids:
                                draft_finished_flags[draft_idx] = True
                    
                    # If all drafts are finished, break early
                    if draft_finished_flags.all():
                        break
                    
                    # Update contexts for next iteration
                    # Only update contexts for non-finished drafts to continue generating
                    draft_contexts = torch.cat([
                        draft_contexts,
                        next_toks.unsqueeze(1)
                    ], dim=1)
                    prev_pos = draft_contexts.shape[1] - 1
                
                # Score all drafts and select the best one (lowest p-value)
                best_draft = None
                best_pvalue = float('inf')
                best_draft_finished = False
                
                for draft_idx in range(self.num_drafts):
                    draft_tokens = draft_tokens_list[draft_idx]
                    draft_pvalue = self._compute_draft_score(context_tokens, draft_tokens)
                    
                    if draft_pvalue < best_pvalue:
                        best_pvalue = draft_pvalue
                        best_draft = draft_tokens
                        best_draft_finished = draft_finished_flags[draft_idx].item()
                
                # Add the best draft to the tokens
                for tok_idx, tok_id in enumerate(best_draft):
                    if cur_pos + tok_idx < total_len:
                        tokens[batch_idx, cur_pos + tok_idx] = tok_id
                
                # Check if this sequence finished
                if best_draft_finished:
                    finished[batch_idx] = True
            
            # Move to next chunk
            cur_pos += chunk_len
            
            # If all sequences are finished, break early
            if finished.all():
                break
        
        # Decode outputs
        if self.eos_id is None:
            eos_ids = []
        else:
            eos_ids = self.eos_id if isinstance(self.eos_id, list) else [self.eos_id]
        decoded = []
        
        for i, t in enumerate(tokens.tolist()):
            gen_start = len(prompt_tokens[i])
            # cut from start to max_gen_len
            t = t[gen_start: gen_start + max_gen_len]
            # cut to eos tok if any
            try:
                eos_positions = [t.index(eos) for eos in eos_ids if eos in t]
                if eos_positions:
                    t = t[:min(eos_positions)]
            except ValueError:
                pass
            decoded.append(self.tokenizer.decode(t))

        return decoded


class TextSealGenerator(WmGenerator):
    """Generate text with TextSeal's dual-key Gumbel-max watermark."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
    ):
        super().__init__(model, tokenizer, wm_args)
        self.key_a = wm_args.key_a
        self.key_b = wm_args.key_b

    def sample_next(
        self,
        logits: torch.FloatTensor,
        ngram_tokens: torch.LongTensor,
        temperature: float = 0.8,
        top_p: float = 0.95,
        return_probs: bool = False,
    ) -> torch.LongTensor:
        if return_probs:
            raise NotImplementedError("return_probs=True not implemented for TextSealGenerator")
        if temperature <= 0:
            return torch.argmax(logits, dim=-1).reshape(-1)

        probs = torch.softmax(logits / temperature, dim=-1)
        probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
        probs_sum = torch.cumsum(probs_sort, dim=-1)
        mask = probs_sum - probs_sort > top_p
        probs_sort[mask] = 0.0
        probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))

        if logits.is_cuda:
            r_a, r_b = fast_prf_dual(ngram_tokens, probs_idx, self.key_a, self.key_b)
        else:
            r_a, r_b = prf_dual(ngram_tokens, probs_idx, self.key_a, self.key_b)

        if self.wm_args.repeated_windows == "per_key":
            return self._sample_per_key(probs_sort, probs_idx, ngram_tokens, r_a, r_b)
        r = torch.where(self.use_key_a(logits.shape[0], logits.device).unsqueeze(1), r_a, r_b)
        scores = torch.log(r + 1e-30) / (probs_sort + 1e-30)
        next_token = torch.argmax(scores, dim=-1, keepdim=True)
        return torch.gather(probs_idx, -1, next_token).reshape(-1)

    def _sample_per_key(self, probs_sort, probs_idx, ngram_tokens, r_a, r_b) -> torch.LongTensor:
        """Each key's values at a window are used at most once per answer: the routed key if unused, else the other key,
        else a draw without watermark."""
        keyed = torch.stack([torch.gather(probs_idx, -1, torch.argmax(torch.log(r + 1e-30) / (probs_sort + 1e-30), dim=-1, keepdim=True))[:, 0]
                             for r in (r_a, r_b)], 1)  # b 2
        use_a = self.use_key_a(probs_sort.shape[0], probs_sort.device).tolist()
        next_token = torch.gather(probs_idx, -1, torch.multinomial(probs_sort, 1))[:, 0]
        windows = [tuple(w) for w in ngram_tokens.tolist()]
        for ii, generating in enumerate(self._rows):
            if not generating:
                continue
            first = 0 if use_a[ii] else 1
            for k in (first, 1 - first):
                if (windows[ii], k) not in self._seen[ii]:
                    self._seen[ii].add((windows[ii], k))
                    next_token[ii] = keyed[ii, k]
                    break
        return next_token


class CopulaGenerator(WmGenerator):
    """
    Copula race: next token = argmin_v E_v / p_v with keyed copula clocks (core.copula_clocks).
    textseal2: TextSeal2, the virtual key G* = (G_A + G_B) / sqrt 2 blended with fresh noise by rho.
    automark: AutoMark's copula, key A blended with fresh noise by rho.
    Distortion-free for any key; detection scores -log Phi(-G*) (TextSeal2Detector) or -log(1 - u_A) (GumbelmaxDetector).
    """

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, wm_args: WatermarkConfig):
        super().__init__(model, tokenizer, wm_args)
        self.keys = [wm_args.key_a, wm_args.key_b] if wm_args.watermark_type == "textseal2" else [wm_args.key_a]

    def sample_next(self, logits: torch.FloatTensor, ngram_tokens: torch.LongTensor, temperature: float = 0.8, top_p: float = 0.95) -> torch.LongTensor:
        if temperature <= 0:
            return torch.argmax(logits, dim=-1).reshape(-1)
        _, probs_sort, probs_idx = topp_law(logits, temperature, top_p)
        clocks = copula_clocks(ngram_tokens, probs_idx, self.keys, self.wm_args.rho, self.wm_args.prf, eps=1e-7)
        return torch.gather(probs_idx, -1, race(clocks, probs_sort)[:, None]).reshape(-1)


class TextGrainGenerator(WmGenerator):
    """textGrain (textseal.watermarking.textgrain): a fresh draw from the keyed law Q(. | J) of an entropy-budgeted coupling."""

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, wm_args: WatermarkConfig):
        super().__init__(model, tokenizer, wm_args)
        self.cfg = TextGrainConfig(key=wm_args.secret_key, h=wm_args.ngram, B=wm_args.textgrain_blocks, m=wm_args.textgrain_columns,
                                   beta=wm_args.textgrain_beta)

    def sample_next(self, logits: torch.FloatTensor, ngram_tokens: torch.LongTensor, temperature: float = 0.8, top_p: float = 0.95) -> torch.LongTensor:
        if temperature <= 0:
            return torch.argmax(logits, dim=-1).reshape(-1)
        _, probs_sort, probs_idx = topp_law(logits, temperature, top_p)
        law, ids, _ = textgrain_law(probs_sort, probs_idx, ngram_tokens, self.cfg, self.wm_args.textgrain_solver)
        return ids.gather(1, torch.multinomial(law.float(), 1)).reshape(-1)


class BeamSearchGenerator(WmGenerator):
    """
    General beam search decoder for any watermarking method (except Gumbelmax).
    
    Algorithm:
    1. BIAS: Use any watermarked generation to guide beam search (biased model)
    2. BEAM SEARCH: Maintain B candidate sequences, expanding with biased model
       - Deterministic: Select top-V tokens by probability (default: V=B)
       - Stochastic: Sample V candidates from the distribution
    3. FILTER: Score all BxV sequences using:
       - Original (unbiased) model probabilities (default)
       - Biased (watermarked) probabilities (optional)
    4. SELECT: Return top-B sequences with best quality score (lowest perplexity)
    
    Important: For methods like greenlist after top-p that modify probabilities,
    we track watermarked probabilities for proper scoring when use_biased_for_scoring=True.
    
    Parameters:
        base_generator: The watermarked generator to use for biased generation
        beam_width (B): Number of sequences to maintain
        candidates_per_beam (V): Number of candidates to expand per beam (default: B)
        stochastic: If True, sample V candidates; if False, take top-V deterministic
        use_biased_for_scoring: If True, score with biased model; if False, use original
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        wm_args: WatermarkConfig,
        beam_width: int = 5,
        candidates_per_beam: int = None,
        stochastic: bool = False,
        use_biased_for_scoring: bool = False,
    ):
        super().__init__(model, tokenizer, wm_args)
        
        # Check if watermark type is compatible with beam search
        if wm_args.watermark_type.lower() in ["gumbelmax", "watermax", "textseal"]:
            raise ValueError(f"{wm_args.watermark_type} watermarking is not compatible with beam search")
        
        self.beam_width = beam_width
        self.candidates_per_beam = candidates_per_beam if candidates_per_beam is not None else beam_width
        self.stochastic = stochastic
        self.use_biased_for_scoring = use_biased_for_scoring
        
        # Create the base watermarked generator
        self.base_generator = build_generator(model, tokenizer, wm_args)

    def _reorder_cache(
        self, 
        past_key_values: DynamicCache, 
        beam_indices: torch.LongTensor
    ) -> DynamicCache:
        """
        Reorder the KV cache according to selected beam indices.
        
        Handles multi-GPU scenarios by moving indices to each layer's device.
        Returns a new DynamicCache with reordered tensors.
        """
        new_cache = DynamicCache()
        for layer_idx in range(len(past_key_values)):
            keys, values = past_key_values[layer_idx]
            device = keys.device
            layer_indices = beam_indices.to(device)
            new_cache.update(keys[layer_indices, ...], values[layer_indices, ...], layer_idx)
        return new_cache
    
    def _expand_cache(
        self, 
        past_key_values: DynamicCache, 
        num_beams: int
    ) -> DynamicCache:
        """
        Expand the KV cache from batch size 1 to num_beams by repeating.
        
        Handles multi-GPU scenarios by operating on each layer individually.
        Returns a new DynamicCache with expanded tensors.
        """
        new_cache = DynamicCache()
        for layer_idx in range(len(past_key_values)):
            keys, values = past_key_values[layer_idx]
            new_cache.update(
                keys.repeat_interleave(num_beams, dim=0),
                values.repeat_interleave(num_beams, dim=0),
                layer_idx
            )
        return new_cache
    
    @torch.no_grad()
    def generate(
        self,
        prompts: list[str],
        max_gen_len: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> list[str]:
        """
        Generate text using beam search with watermarking and KV caching.
        
        Uses incremental decoding: only the new token is passed to the model,
        with past_key_values containing cached attention states. When beams are
        reordered, the cache is also reordered to maintain consistency.
        """
        if temperature <= 0:
            raise ValueError("BeamSearchGenerator requires temperature > 0")
            
        bsz = len(prompts)
        prompt_tokens = self._encode_prompts(prompts)
        max_prompt_size = max([len(t) for t in prompt_tokens])
        total_len = min(self.max_seq_len, max_gen_len + max_prompt_size)
        if self.eos_id is None:
            eos_ids = []
        else:
            eos_ids = self.eos_id if isinstance(self.eos_id, list) else [self.eos_id]
        
        B = self.beam_width
        V = self.candidates_per_beam
        decoded = []
        
        # Process each prompt separately (beam search is per-prompt)
        for prompt_idx in range(bsz):
            prompt_tok = prompt_tokens[prompt_idx]
            prompt_len = len(prompt_tok)
            max_new_tokens = min(max_gen_len, total_len - prompt_len)
            
            # Initialize: encode prompt once with use_cache=True (cache initialized internally)
            prompt_tensor = torch.tensor([prompt_tok], device=self.model.device)  # (1, prompt_len)
            outputs = self.model(prompt_tensor, past_key_values=None, use_cache=True)
            
            # Expand prompt output to B beams by repeating the KV cache
            past_key_values = self._expand_cache(outputs.past_key_values, B)
            logits = outputs.logits[:, -1, :].repeat(B, 1)  # (B, vocab_size)
            
            # Initialize beam state
            beam_sequences = prompt_tensor.expand(B, -1).clone()  # (B, prompt_len)
            beam_scores = torch.zeros(B, device=self.model.device)
            beam_active = torch.ones(B, dtype=torch.bool, device=self.model.device)
            
            # Generate tokens autoregressively with caching
            for step in range(max_new_tokens):
                # Get n-gram context for watermarking
                ngram_tokens = beam_sequences[:, -self.ngram:]  # (B, ngram)
                
                # Compute original and watermarked probabilities
                original_probs = torch.softmax(logits / temperature, dim=-1)
                _, watermarked_probs = self.base_generator.sample_next(
                    logits, ngram_tokens, temperature, top_p, return_probs=True
                )
                
                # Choose scoring probabilities
                scoring_probs = watermarked_probs if self.use_biased_for_scoring else original_probs
                
                # Get V candidate tokens per beam
                if self.stochastic:
                    candidate_indices = torch.multinomial(
                        watermarked_probs, num_samples=V, replacement=True
                    )  # (B, V)
                else:
                    _, candidate_indices = torch.topk(watermarked_probs, k=V, dim=-1)  # (B, V)
                
                # Score candidates: current_score + log(scoring_prob)
                batch_idx = torch.arange(B, device=self.model.device).unsqueeze(1)
                candidate_log_probs = torch.log(scoring_probs[batch_idx, candidate_indices] + 1e-10)
                candidate_scores = beam_scores.unsqueeze(1) + candidate_log_probs  # (B, V)
                
                # Flatten and select top-B candidates
                scores_flat = candidate_scores.view(-1)  # (B*V,)
                tokens_flat = candidate_indices.view(-1)  # (B*V,)
                beam_origins = torch.arange(B, device=self.model.device).unsqueeze(1).expand(-1, V).reshape(-1)
                
                top_scores, top_indices = torch.topk(scores_flat, k=B)
                selected_beam_indices = beam_origins[top_indices]  # Which beam each winner came from
                selected_tokens = tokens_flat[top_indices]  # (B,)
                
                # Reorder cache and sequences according to beam selection
                past_key_values = self._reorder_cache(past_key_values, selected_beam_indices)
                beam_sequences = torch.cat([
                    beam_sequences[selected_beam_indices],
                    selected_tokens.unsqueeze(1)
                ], dim=1)
                beam_scores = top_scores
                
                # Check for EOS
                for eos_id in eos_ids:
                    beam_active &= (selected_tokens != eos_id)
                if not beam_active.any():
                    break
                
                # Forward pass with only the new token (KV cache handles context)
                outputs = self.model(
                    selected_tokens.unsqueeze(1),
                    past_key_values=past_key_values,
                    use_cache=True
                )
                past_key_values = outputs.past_key_values
                logits = outputs.logits[:, -1, :]  # (B, vocab_size)
            
            # Select best sequence
            best_idx = torch.argmax(beam_scores).item()
            best_sequence = beam_sequences[best_idx].tolist()
            decoded.append(best_sequence)
        
        # Post-process: trim to max_gen_len and remove EOS tokens
        for i, t in enumerate(decoded):
            t = t[len(prompt_tokens[i]): len(prompt_tokens[i]) + max_gen_len]
            try:
                eos_positions = [t.index(eos) for eos in eos_ids if eos in t]
                if eos_positions:
                    t = t[:min(eos_positions)]
            except ValueError:
                pass
            decoded[i] = self.tokenizer.decode(t)
        
        return decoded


def build_generator(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    wm_args: WatermarkConfig,
    beam_width: int = None,
    candidates_per_beam: int = None,
    stochastic_beam: bool = False,
    use_biased_for_scoring: bool = False,
) -> WmGenerator:
    """
    Factory method to build the appropriate watermarked generator.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        wm_args: Watermark arguments
        beam_width: If specified, use beam search with this width (None = standard sampling)
        candidates_per_beam: Number of candidates per beam (default: beam_width)
        stochastic_beam: If True, sample candidates; if False, use top-k
        use_biased_for_scoring: If True, score with watermarked probs; if False, use original
        
    Returns:
        WmGenerator instance (either standard or beam search)
    """
    # replace sampling method based on watermark type
    # For WaterMax, set sampling method based on base_watermark
    if wm_args.watermark_type == "watermax":
        if wm_args.base_watermark in ["greenlist", "synthid", "dipmark"]:
            sampling_method = "binary"
        else:
            sampling_method = "uniform"
    # For other watermark types, set sampling method as usual
    elif wm_args.watermark_type in ["greenlist", "morphmark"] or wm_args.watermark_type.startswith("synthid"):
        sampling_method = "binary" 
    else:
        sampling_method = "uniform"
    wm_args = replace(wm_args, method=sampling_method)
    
    # If beam search is requested, wrap in BeamSearchGenerator
    if beam_width is not None and beam_width > 1:
        return BeamSearchGenerator(
            model=model,
            tokenizer=tokenizer,
            wm_args=wm_args,
            beam_width=beam_width,
            candidates_per_beam=candidates_per_beam,
            stochastic=stochastic_beam,
            use_biased_for_scoring=use_biased_for_scoring,
        )
    
    # build base generator (standard sampling)
    if wm_args.watermark_type == "greenlist":
        base_generator = GreenlistGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type == "gumbelmax":
        base_generator = GumbelmaxGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type == "textseal":
        base_generator = TextSealGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type in ("textseal2", "automark"):
        base_generator = CopulaGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type == "textgrain":
        base_generator = TextGrainGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type == "dipmark":
        base_generator = DipmarkGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type == "morphmark":
        base_generator = MorphMarkGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type.startswith("synthid"):
        base_generator = SynthidGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type == "watermax":
        base_generator = WaterMaxGenerator(model, tokenizer, wm_args)
    elif wm_args.watermark_type == "none":
        base_generator = WmGenerator(model, tokenizer, wm_args)
    else:
        raise ValueError(f"Unknown watermark type: {wm_args.watermark_type}")
    
    return base_generator
