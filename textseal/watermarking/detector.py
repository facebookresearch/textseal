# Copyright (c) Meta Platforms, Inc. and affiliates.

import functools
import glob
import math
import os

import numpy as np
from dataclasses import dataclass, replace
from scipy import special
from scipy import stats

import torch
from transformers import PreTrainedTokenizer, PreTrainedModel

from textseal.watermarking import wmbasin
from textseal.watermarking.config import DUAL_KEY_OFFSET, WatermarkConfig
from textseal.watermarking.core import (
    _M,
    _P2,
    SYNTHID_ROUND_STRIDE,
    _weighted_sum,
    copula_scores,
    keyed_uniform,
    score_listed_tokens,
    synthid_official_g_values,
)
from textseal.watermarking.textgrain import TextGrainConfig, score_pairs
from textseal.watermarking.wmbasin import WMBasinProbe


def _token_ids(tokenizer, texts: list) -> list[list[int]]:
    """Token ids of texts; lists of ids are passed through (scoring generated ids avoids re-tokenization)."""
    if texts and not isinstance(texts[0], str):
        return [list(x) for x in texts]
    if hasattr(tokenizer, 'encode') and hasattr(tokenizer, 'decode') and not hasattr(tokenizer, 'add_special_tokens'):
        # TikTokenTokenizer from textseal.wmtraining.lingua (doesn't have add_special_tokens method)
        return [tokenizer.encode(x, add_bos=False, add_eos=False) for x in texts]
    return [tokenizer.encode(x, add_special_tokens=False) for x in texts]

class WmDetector():
    def __init__(self, 
            tokenizer: PreTrainedTokenizer, 
            wm_args: WatermarkConfig,
            model: PreTrainedModel = None,
        ):
        # model config
        self.tokenizer = tokenizer
        self.model = model
        # Get vocab size generically
        self.vocab_size = self._get_vocab_size()
        # watermark config
        self.wm_args = wm_args
        self.ngram = wm_args.ngram
        self.secret_key = wm_args.secret_key
        self.alpha = wm_args.mixing_alpha if wm_args.key_routing else 1.0  # weight of key A
    
    def _get_vocab_size(self) -> int:
        """Get vocabulary size in a generic way."""
        # Try different ways to get vocab size
        if self.model is not None:
            if hasattr(self.model.config, 'text_config') and hasattr(self.model.config.text_config, 'vocab_size'):
                return self.model.config.text_config.vocab_size
            elif hasattr(self.model.config, 'vocab_size'):
                return self.model.config.vocab_size
        elif hasattr(self.tokenizer, 'vocab_size'):
            return self.tokenizer.vocab_size
        elif hasattr(self.tokenizer, 'get_vocab'):
            return len(self.tokenizer.get_vocab())
        else:
            # Fallback: use a reasonable default
            return 128256  # Common vocab size for modern models

    @torch.no_grad()
    def compute_token_entropies(self, tokens: list[int], temperature: float = 1.0) -> list[float]:
        """
        Compute entropy of model's output distribution for each token position.
        Args:
            tokens_tensor: list of token ids
            temperature: temperature for softmax (default 1.0)
        """
        if self.model is None:
            raise ValueError("Model is required for entropy computation")
        if len(tokens) <= 1:
            return []

        device = next(self.model.parameters()).device
        prefix = _default_prefix_ids(self.tokenizer)
        tokens_tensor = torch.tensor([prefix + list(tokens)], device=device)

        # Forward pass to get logits predicting tokens[1:] conditioned on prefix + tokens[:t]
        outputs = self.model(tokens_tensor[..., :-1])
        logits = outputs.logits[:, len(prefix):]

        # Compute entropy for each position
        probs = torch.softmax(logits / temperature, dim=-1)
        log_probs = torch.where(probs > 0, probs.log(), torch.zeros_like(probs))
        entropy = -(probs * log_probs).sum(dim=-1)

        return entropy.squeeze(0).tolist()
    
    def get_scores_by_t(
        self, 
        texts: list[str], 
        scoring_method: str="none",
        ntoks_max: int = None,
        return_aux: bool = False,
        entropy_threshold: float = None,
        seen_windows: set = None,
        precomputed_entropies: list = None,
        per_key: bool = False,
    ) -> list[list[float]]:
        """
        Get score increment for each token in list of texts.
        Args:
            texts: list of texts, or of token id lists
            scoring_method: 
                'none': score all ngrams
                'v1': only score tokens for which wm window is unique
                'v2': only score unique {wm window+tok} is unique
            ntoks_max: maximum number of tokens
            return_aux: if True, return masks of scored tokens information
            entropy_threshold: if set, only score tokens with entropy < threshold
            seen_windows: if provided, persist deduplication across multiple calls
            precomputed_entropies: if provided, use these instead of recomputing (list of lists)
            per_key: if True, each score is the (key A, key B) pair from score_keys
        Output:
            score_lists: list of [score increments for every token] for each text
            masks_lists (optional): list of [1 if token is scored, 0 otherwise] for each text
        """
        bsz = len(texts)
        tokens_id = _token_ids(self.tokenizer, texts)
        if ntoks_max is not None:
            tokens_id = [x[:ntoks_max] for x in tokens_id]
        
        # Use precomputed entropies or compute them if threshold is set
        entropies_list = []
        if entropy_threshold is not None:
            if precomputed_entropies is not None:
                # Use precomputed entropies (big optimization for multiple thresholds)
                entropies_list = precomputed_entropies
            else:
                # Compute entropies
                for tokens in tokens_id:
                    entropies = self.compute_token_entropies(tokens)
                    entropies_list.append(entropies)
        
        score_lists = []
        masks_lists = []
        for ii in range(bsz):
            total_len = len(tokens_id[ii])
            start_pos = self.ngram
            rts = []  # list of score increments for each token
            mask_scored = []  # stores 1 for token if scored, 0 otherwise
            
            # Get entropies for this text if available
            entropies = entropies_list[ii] if entropies_list else None
            
            for cur_pos in range(start_pos, total_len):
                ngram_tokens = tokens_id[ii][cur_pos-self.ngram:cur_pos] # h
                mask_scored += [0]  # 0 by default
                
                # Check entropy threshold if enabled
                if entropy_threshold is not None and entropies is not None:
                    # entropies[i] corresponds to token at position i+1
                    entropy_idx = cur_pos - 1
                    if entropy_idx < len(entropies):
                        token_entropy = entropies[entropy_idx]
                        if token_entropy < entropy_threshold:
                            continue  # Skip this token due to low entropy (too predictable)
                if scoring_method == 'v1':
                    tup_for_unique = tuple(ngram_tokens)
                    if seen_windows is not None:
                        if tup_for_unique in seen_windows:
                            continue
                        seen_windows.add(tup_for_unique)
                elif scoring_method == 'v2':
                    tup_for_unique = tuple(ngram_tokens + tokens_id[ii][cur_pos:cur_pos+1])
                    if seen_windows is not None:
                        if tup_for_unique in seen_windows:
                            continue
                        seen_windows.add(tup_for_unique)
                mask_scored[-1] = 1  # 1 since we are scoring this token
                rt = (self.score_keys if per_key else self.score_tok)(ngram_tokens, tokens_id[ii][cur_pos])
                rts.append(rt)
            score_lists.append(rts)
            masks_lists.append(mask_scored)
        if return_aux:
            return score_lists, masks_lists
        return score_lists

    def get_pvalues(
            self, 
            scores: list[list[float]], 
            eps: float=1e-200
        ) -> np.array:
        """
        Get p-value for each text.
        Args:
            scores: list of [list of score increments for each token] for each text
        Output:
            pvalues: np array of p-values for each text
        """
        pvalues = []
        scores = np.asarray(scores)  # bsz x ntoks
        for ss in scores:
            ntoks = ss.shape[0]
            final_score = ss.sum(axis=0) if ntoks != 0 else -1.0
            pval = self.get_pvalue(final_score, ntoks, eps=eps)
            pvalues.append(pval)
        return np.asarray(pvalues)  # bsz

    def get_pvalues_by_t(
            self, 
            scores: list[float],
            eps: float=1e-200
        ) -> list[float]:
        """Get p-value for each text, at each scored token."""
        pvalues = []
        cum_score = 0
        cum_toks = 0
        for ss in scores:
            cum_score += ss
            cum_toks += 1
            pvalue = self.get_pvalue(cum_score, cum_toks, eps)
            pvalues.append(pvalue)
        return pvalues
    
    def score_tok(self, ngram_tokens: list[int], token_id: int) -> float:
        """ for each token in the text, compute the score increment """
        return 0
    
    def get_pvalue(self, score: float, ntoks: int, eps: float) -> float:
        """ compute the p-value for a couple of score and number of tokens """
        return 0.5


class GreenlistDetector(WmDetector):

    def __init__(self, 
            tokenizer: PreTrainedTokenizer,
            wm_args: WatermarkConfig,
            model: PreTrainedModel = None,
            **kwargs):
        super().__init__(tokenizer, wm_args, model, **kwargs)
        self.gamma = wm_args.gamma
        self.delta = wm_args.delta
    
    def score_tok(self, ngram_tokens, token_id):
        """ 
        score_t = 1 if token_id in greenlist else 0 
        """
        if self.wm_args.key_routing:  # fused score: keys A and B weighted by their routing probabilities
            score_a, score_b = self.score_keys(ngram_tokens, token_id)
            return self.alpha * score_a + (1 - self.alpha) * score_b
        # Use the unified scoring function for the GreenlistDetector
        ngram_tokens_tensor = torch.tensor(ngram_tokens).unsqueeze(0)  # Shape: (1, ngram)
        scores = score_listed_tokens(ngram_tokens_tensor, self.wm_args, [token_id])
        return scores[0, 0].item()

    def score_keys(self, ngram_tokens, token_id):
        """ (score under key A, score under key B) """
        ngram_tokens_tensor = torch.tensor(ngram_tokens).unsqueeze(0)  # Shape: (1, ngram)
        return tuple(
            score_listed_tokens(ngram_tokens_tensor, replace(self.wm_args, secret_key=key), [token_id])[0, 0].item()
            for key in (self.wm_args.key_a, self.wm_args.key_b)
        )
                
    def get_pvalue(self, score: int, ntoks: int, eps: float, alpha: float = None):
        """ 
        Compute p-value from binomial distribution with mid-p correction.
        Mid-p = P(X > score) + 0.5 * P(X = score)
        This improves uniformity of p-values under H0 for discrete distributions.
        alpha: weight of key A in score (default self.alpha; 1.0 = single key).
        """
        a = self.alpha if alpha is None else alpha
        if a != 1.0:
            if a == 0.5:  # 2 * score = X_A + X_B ~ Binomial(2 * ntoks, gamma): exact test below
                score, ntoks = 2 * score, 2 * ntoks
            else:  # weighted sum of two binomials: z-test
                if ntoks == 0:
                    return 1.0
                var = (a ** 2 + (1 - a) ** 2) * self.gamma * (1 - self.gamma)
                z_score = (score - self.gamma * ntoks) / np.sqrt(ntoks * var)
                return max(1 - special.ndtr(z_score), eps)
        # P(X >= score) using upper tail
        pvalue_upper = special.betainc(score, 1 + ntoks - score, self.gamma)
        # P(X = score) using binomial PMF
        pmf = stats.binom.pmf(score, ntoks, self.gamma)
        # Mid-p correction
        pvalue = pvalue_upper - 0.5 * pmf
        return max(pvalue, eps)


class GumbelmaxDetector(WmDetector):

    def __init__(self, 
            tokenizer: PreTrainedTokenizer,
            wm_args: WatermarkConfig,
            model: PreTrainedModel = None,
            **kwargs):
        super().__init__(tokenizer, wm_args, model, **kwargs)
    
    def score_tok(self, ngram_tokens, token_id):
        """ 
        score_t = -log(1 - rt[token_id])
        """
        # Use the unified scoring function for the GumbelmaxDetector
        ngram_tokens_tensor = torch.tensor(ngram_tokens).unsqueeze(0)  # Shape: (1, ngram)
        scores = score_listed_tokens(ngram_tokens_tensor, self.wm_args, [token_id])
        score_log = -(1 - scores[0, 0]).log()
        return score_log.item()
 
    def get_pvalue(self, score: float, ntoks: int, eps: float):
        """ from cdf of a gamma distribution """
        pvalue = special.gammaincc(ntoks, score)
        return max(pvalue, eps)


class SynthidDetector(WmDetector):

    def __init__(self, 
            tokenizer: PreTrainedTokenizer,
            wm_args: WatermarkConfig,
            model: PreTrainedModel = None,
            weighted: bool = False,
            **kwargs):
        super().__init__(tokenizer, wm_args, model, **kwargs)
        self.weighted = weighted
        self._compute_weights()
    
    def _compute_weights(self):
        """Compute and normalize the weights alpha_ell for weighted scoring."""
        # Get settings.
        d = self.wm_args.depth
        gamma = self.wm_args.gamma

        if self.weighted:
            # Compute weights: alpha_1 = kappa = 10, ..., alpha_m = mu = 1
            weights = np.linspace(10.0, 1.0, d)
            weights = weights * d / weights.sum() # Normalize
        else:
            weights = np.ones(d)
        self.weights = torch.tensor(weights).float()

        # Precompute mean and variance for weighted Z-test under null (Bernoulli(gamma))
        # null_mean = gamma * sum(alpha_ell) = gamma * m (since weights sum to m)
        # null_variance = gamma*(1-gamma) * sum(alpha_ell^2)
        self.null_mean = gamma * d
        self.null_variance = (gamma * (1.0 - gamma)) * (weights ** 2).sum()

    def score_tok(self, ngram_tokens, token_id):
        """ 
        score_depth = 1 if token_id in greenlist_depth else 0 
        """
        if self.wm_args.key_routing:  # fused score: keys A and B weighted by their routing probabilities
            score_a, score_b = self.score_keys(ngram_tokens, token_id)
            return self.alpha * score_a + (1 - self.alpha) * score_b
        return self._score_key(ngram_tokens, token_id, self.wm_args.secret_key)

    def score_keys(self, ngram_tokens, token_id):
        """ (score under key A, score under key B) """
        return tuple(self._score_key(ngram_tokens, token_id, key) for key in (self.wm_args.key_a, self.wm_args.key_b))

    def _score_key(self, ngram_tokens, token_id, key):
        ngram_tokens_tensor = torch.tensor(ngram_tokens).unsqueeze(0)  # Shape: (1, ngram)
        if self.wm_args.synthid_hash == "official":
            g = synthid_official_g_values(ngram_tokens_tensor, torch.tensor([[token_id]]), key, self.wm_args.depth)[0, 0].cpu()
            return (g * self.weights).sum().item()
        scores = score_listed_tokens(
            ngram_tokens_tensor, 
            replace(self.wm_args, secret_key=key), 
            [token_id + SYNTHID_ROUND_STRIDE * dd for dd in range(0, self.wm_args.depth)]
        ) # Shape: (1, depth)
        weighted_score = (scores[0] * self.weights).sum() # sum over depth
        return weighted_score.item()
                
    def get_pvalue(self, score: float, ntoks: int, eps: float, alpha: float = None):
        a = self.alpha if alpha is None else alpha  # weight of key A in score; 1.0 = single key
        if a != 1.0:
            if a == 0.5 and not self.weighted:  # 2 * score ~ Binomial(2 * ntoks * depth, gamma): exact test below
                score, ntoks = 2 * score, 2 * ntoks
            else:  # weighted sum: z-test
                if ntoks == 0:
                    return 1.0
                var = (a ** 2 + (1 - a) ** 2) * self.null_variance
                z_score = (score - self.null_mean * ntoks) / np.sqrt(ntoks * var)
                return max(1 - special.ndtr(z_score), eps)
        if not self.weighted:
            # From cdf of a binomial distribution with mid-p correction.
            # Here score is sum over depths, so ntoks is multiplied by depth.
            total_trials = ntoks * self.wm_args.depth
            pvalue_upper = special.betainc(
                score, 
                1 + total_trials - score, 
                self.wm_args.gamma
            )
            # Mid-p correction
            pmf = stats.binom.pmf(int(score), total_trials, self.wm_args.gamma)
            pvalue = pvalue_upper - 0.5 * pmf
        else:
            """ 
            Z-test based p-value for weighted sum.
            The score is the sum over T tokens of weighted sums.
            Under null: Normal(T * null_mean, T * null_variance)
            We compute: 1 - CDF(score / (ntoks * m))
            """
            if ntoks == 0:
                return 1.0
            avg_score = score / ntoks 
            std_dev = np.sqrt(self.null_variance / ntoks) # std of average
            z_score = (avg_score - self.null_mean) / std_dev if std_dev > 0 else 0
            pvalue = 1 - special.ndtr(z_score) # CDF(z_score)
        return max(pvalue, eps)


def _gumbel_score(r: float) -> float:
    return -(1 - r).log().item()


class TextSealDetector:
    """Dual-key entropy-aware TextSeal detector."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        wm_config: WatermarkConfig,
        model: PreTrainedModel = None,
        scoring_method: str = "v2",
    ):
        self.tokenizer = tokenizer
        self.wm_config = wm_config
        self.ngram = wm_config.ngram
        self.key_a = wm_config.key_a
        self.key_b = wm_config.key_b
        self.alpha = wm_config.mixing_alpha
        self.model = model
        self.scoring_method = scoring_method

    @torch.no_grad()
    def _compute_entropies(self, token_ids: list[int]) -> list[float]:
        if self.model is None or len(token_ids) <= 1:
            return []
        device = next(self.model.parameters()).device
        prefix = _default_prefix_ids(self.tokenizer)
        tokens = torch.tensor([prefix + list(token_ids[:-1])], device=device)
        logits = self.model(tokens).logits[:, len(prefix):]
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
        return entropy.squeeze(0).tolist()

    @torch.no_grad()
    def _compute_entropies_batch(self, token_lists: list[list[int]]) -> list[list[float]]:
        if self.model is None or not token_lists:
            return [[] for _ in token_lists]

        device = next(self.model.parameters()).device
        prefix = _default_prefix_ids(self.tokenizer)
        p_len = len(prefix)
        seq_lists = [prefix + list(tokens) for tokens in token_lists]
        lengths = [len(tokens) for tokens in token_lists]
        max_len = max(len(s) for s in seq_lists)
        padded = []
        attention_masks = []
        for seq in seq_lists:
            pad_len = max_len - len(seq)
            padded.append([0] * pad_len + seq)
            attention_masks.append([0] * pad_len + [1] * len(seq))

        input_ids = torch.tensor(padded, device=device)
        attention_mask = torch.tensor(attention_masks, device=device)
        outputs = self.model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)

        results = []
        for ii, seq_len in enumerate(lengths):
            if seq_len <= 1:
                results.append([])
                continue
            start = max_len - (p_len + seq_len) + p_len
            results.append(entropy[ii, start:start + seq_len - 1].tolist())
        return results

    @staticmethod
    def _entropy_weight(entropy: float, entropy_min: float, entropy_max: float) -> float:
        if entropy_max <= entropy_min:
            return 1.0
        ratio = max(0.0, min(1.0, (entropy - entropy_min) / (entropy_max - entropy_min)))
        return 0.1 + 0.9 * ratio

    def _score_text(
        self,
        token_ids: list[int],
        entropies: list[float] | None,
        scoring_method: str | None = None,
    ) -> dict:
        scoring_method = scoring_method or self.scoring_method
        base_var = self.alpha ** 2 + (1 - self.alpha) ** 2

        if len(token_ids) <= self.ngram:
            return {"p_value": 1.0, "n_tokens": 0, "detected": False, "entropy_weighted": False}

        fused_scores = []
        scored_entropies = []
        seen = set()

        for pos in range(self.ngram, len(token_ids)):
            ctx = token_ids[pos - self.ngram:pos]
            tok = token_ids[pos]
            if scoring_method == "v1":
                dedup_key = tuple(ctx)
            elif scoring_method == "v2":
                dedup_key = tuple(ctx) + (tok,)
            else:
                dedup_key = None

            if dedup_key is not None:
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

            ctx_tensor = torch.tensor([ctx])
            config_a = replace(self.wm_config, secret_key=self.key_a)
            config_b = replace(self.wm_config, secret_key=self.key_b)
            r_a = score_listed_tokens(ctx_tensor, config_a, [tok])[0, 0]
            r_b = score_listed_tokens(ctx_tensor, config_b, [tok])[0, 0]
            fused_scores.append(self.alpha * _gumbel_score(r_a) + (1 - self.alpha) * _gumbel_score(r_b))

            if entropies is not None and (pos - 1) < len(entropies):
                scored_entropies.append(entropies[pos - 1])

        n_tokens = len(fused_scores)
        if n_tokens == 0:
            return {"p_value": 1.0, "n_tokens": 0, "detected": False, "entropy_weighted": False}

        scores = np.array(fused_scores)
        score_sum = np.sum(scores)
        p_unweighted = float(special.gammaincc(n_tokens / base_var, score_sum / base_var))

        if scored_entropies and len(scored_entropies) == n_tokens:
            entropy_min = min(scored_entropies)
            entropy_max = max(scored_entropies)
            if entropy_max - entropy_min < 1e-6:
                entropy_min, entropy_max = 0.0, 5.0
            weights = np.array([self._entropy_weight(e, entropy_min, entropy_max) for e in scored_entropies])
            weighted_sum = np.sum(weights * scores)
            mu = np.sum(weights)
            var = np.sum(weights ** 2) * base_var
            if var > 1e-10:
                shape = mu ** 2 / var
                scale = var / mu
                p_weighted = float(special.gammaincc(shape, weighted_sum / scale))
            else:
                p_weighted = 1.0
            # The smaller of two p-values is not a p-value; Bonferroni-correct it, as the
            # adaptive ensemble does for its strategies.
            p_value = min(1.0, 2 * min(p_weighted, p_unweighted))
            return {
                "p_value": p_value,
                "p_value_weighted": p_weighted,
                "p_value_unweighted": p_unweighted,
                "n_tokens": n_tokens,
                "detected": p_value < 0.01,
                "entropy_weighted": True,
            }

        return {
            "p_value": p_unweighted,
            "n_tokens": n_tokens,
            "detected": p_unweighted < 0.01,
            "entropy_weighted": False,
        }

    def detect(self, text: str, scoring_method: str | None = None) -> dict:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        entropies = self._compute_entropies(token_ids) if self.model is not None else None
        return self._score_text(token_ids, entropies, scoring_method)

    def get_scores_by_t(
        self,
        texts: list[str],
        scoring_method: str = "none",
        ntoks_max: int = None,
        return_aux: bool = False,
        entropy_threshold: float = None,
        seen_windows: set = None,
        precomputed_entropies: list = None,
        per_key: bool = False,
    ) -> list[list[float]] | tuple[list[list[float]], list[list[int]]]:
        score_lists = []
        masks_lists = []
        for ii, token_ids in enumerate(_token_ids(self.tokenizer, texts)):
            if ntoks_max is not None:
                token_ids = token_ids[:ntoks_max]

            entropies = None
            if entropy_threshold is not None:
                if precomputed_entropies is not None:
                    entropies = precomputed_entropies[ii]
                else:
                    entropies = self._compute_entropies(token_ids)

            scores = []
            mask_scored = []
            local_seen = seen_windows if seen_windows is not None else set()
            config_a = replace(self.wm_config, secret_key=self.key_a)
            config_b = replace(self.wm_config, secret_key=self.key_b)

            for pos in range(self.ngram, len(token_ids)):
                ctx = token_ids[pos - self.ngram:pos]
                tok = token_ids[pos]
                mask_scored.append(0)

                if entropy_threshold is not None and entropies is not None:
                    entropy_idx = pos - 1
                    if entropy_idx < len(entropies) and entropies[entropy_idx] < entropy_threshold:
                        continue

                if scoring_method == "v1":
                    dedup_key = tuple(ctx)
                elif scoring_method == "v2":
                    dedup_key = tuple(ctx) + (tok,)
                else:
                    dedup_key = None

                if dedup_key is not None:
                    if dedup_key in local_seen:
                        continue
                    local_seen.add(dedup_key)

                ctx_tensor = torch.tensor([ctx])
                r_a = score_listed_tokens(ctx_tensor, config_a, [tok])[0, 0]
                r_b = score_listed_tokens(ctx_tensor, config_b, [tok])[0, 0]
                score_a, score_b = _gumbel_score(r_a), _gumbel_score(r_b)
                scores.append((score_a, score_b) if per_key else self.alpha * score_a + (1 - self.alpha) * score_b)
                mask_scored[-1] = 1

            score_lists.append(scores)
            masks_lists.append(mask_scored)

        if return_aux:
            return score_lists, masks_lists
        return score_lists

    def get_pvalue(self, score: float, ntoks: int, eps: float = 1e-200, alpha: float = None) -> float:
        if ntoks == 0:
            return 1.0
        a = self.alpha if alpha is None else alpha  # weight of key A in score; 1.0 = single key
        base_var = a ** 2 + (1 - a) ** 2
        return max(float(special.gammaincc(ntoks / base_var, score / base_var)), eps)

    def detect_batch(self, texts: list[str], scoring_method: str | None = None) -> list[dict]:
        if not texts:
            return []
        token_lists = [self.tokenizer.encode(text, add_special_tokens=False) for text in texts]
        if self.model is not None:
            entropies_list = self._compute_entropies_batch(token_lists)
        else:
            entropies_list = [None] * len(texts)
        return [self._score_text(tokens, entropies, scoring_method) for tokens, entropies in zip(token_lists, entropies_list)]


def _close_unclosed_think(text: str) -> str:
    """If a rendered thinking chat header ends with an open `<think>`, close it before scoring a final answer."""
    if text.rstrip().endswith("<think>"):
        return text + ("" if text.endswith("\n") else "\n") + "</think>\n"
    return text


def _apply_template(tokenizer, messages: list[dict], add_generation_prompt: bool, enable_thinking: bool) -> str | None:
    """Render messages with `tokenizer.apply_chat_template`, passing `enable_thinking` when supported."""
    if not getattr(tokenizer, "chat_template", None) or not hasattr(tokenizer, "apply_chat_template"):
        return None
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        except Exception:
            return None
    except Exception:
        return None


def _default_prefix_ids(tokenizer, prompt: str | None = None, enable_thinking: bool = False) -> list[int]:
    """
    Prefix token ids prepended to an answer before running the centred reference model:
    - With `prompt`: render via the tokenizer's chat template (closing `<think>` when `enable_thinking=False`), or
      encode `prompt` directly for non-chat tokenizers.
    - Without `prompt`: for chat tokenizers, extract the assistant generation header with `enable_thinking` (e.g.
      `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` on Qwen3/3.5, or closed `<think>\\n</think>\\n` on
      DeepSeek-R1-Distill); for non-chat tokenizers, fall back to `[bos_token_id]` if set, else `[]`.
    """
    if prompt is not None:
        rendered = _apply_template(tokenizer, [{"role": "user", "content": prompt}], True, enable_thinking)
        text = _close_unclosed_think(rendered) if rendered is not None and not enable_thinking else (rendered if rendered is not None else prompt)
        return list(_token_ids(tokenizer, [text])[0])
    sentinel = [{"role": "user", "content": "__TEXTSEAL_PREFIX_SENTINEL__"}]
    with_gen = _apply_template(tokenizer, sentinel, True, enable_thinking)
    without_gen = _apply_template(tokenizer, sentinel, False, enable_thinking)
    if with_gen is not None and without_gen is not None and with_gen.startswith(without_gen):
        header = with_gen[len(without_gen):]
        if not enable_thinking:
            header = _close_unclosed_think(header)
        if header:
            return list(_token_ids(tokenizer, [header])[0])
    bos = getattr(tokenizer, "bos_token_id", None)
    return [bos] if bos is not None else []


@torch.no_grad()
def _next_token_topk(model, token_ids: list[int], prefix_ids: list[int] = (), k: int = 16):
    """
    The model's top-k next tokens: row j is its law of token_ids[j] given prefix_ids + token_ids[:j] (NaN for row 0
    without prefix). Returns top_ids (n, k), top_probs (n, k).
    """
    ids, start, n = list(prefix_ids) + list(token_ids), len(prefix_ids), len(token_ids)
    top_ids, top_probs = np.zeros((n, k), dtype=np.int64), np.full((n, k), np.nan)
    if n > (start == 0):
        logits = model(torch.tensor([ids[:-1]], device=next(model.parameters()).device)).logits[0, max(start, 1) - 1:]
        probs, idx = torch.softmax(logits.float(), dim=-1).topk(k, dim=-1)
        top_ids[n - len(idx):], top_probs[n - len(idx):] = idx.cpu().numpy(), probs.double().cpu().numpy()
    return top_ids, top_probs


@functools.lru_cache(maxsize=1)
def _race_weight_tables(npts: int = 241) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Expected shift of the keyed Gaussian of a token of probability p under TextSeal2's race, on log p in [-14, 0]:
    when it wins (mu_token) and when it loses (mu_alternative). Returns (log_p, mu_token, mu_alternative).
    """
    log_p = np.linspace(-14, 0, npts)
    p = np.exp(log_p)
    v = (np.arange(200000) + 0.5) / 200000
    mu_token = np.array([special.ndtri(v**pi).mean() for pi in p]) - special.ndtri(v).mean()
    t = -np.log1p(-(np.arange(600) + 0.5) / 600)
    w = (np.arange(600) + 0.5) / 600
    mu_alternative = np.array([special.ndtri(np.exp(-pi * t)[:, None] * w[None, :]).mean() for pi in p])
    return log_p, mu_token, mu_alternative - special.ndtri(w).mean()


def _cells(ids: np.ndarray, top_ids, top_probs, ngram: int, positions: np.ndarray, race: bool = False):
    """
    Cells (window, token) of the scored positions and (window, a) of the model's top-k alternatives a (row j of
    top_ids / top_probs is the law of token j), with weights +1 and -q_a, or with race=True the expected shift of
    their G* under TextSeal2's race when they win or lose. Without top_ids, the tokens alone. Returns (cells, weights).
    """
    windows = np.lib.stride_tricks.sliding_window_view(ids, ngram)[positions - ngram]
    cells, weights = [np.column_stack([windows, ids[positions]])], [np.ones(len(positions))]
    if top_ids is not None:
        alternatives = np.asarray(top_ids, dtype=np.int64)[positions]
        probs = np.asarray(top_probs, dtype=np.float64)[positions]
        alternative_weights = -probs
        if race:
            log_p, mu_token, mu_alternative = _race_weight_tables()
            hit = alternatives == ids[positions][:, None]
            q_token = np.where(hit.any(1), (probs * hit).sum(1), probs[:, -1])  # unlisted: bounded by the k-th
            weights = [np.interp(np.log(np.maximum(q_token, 1e-12)), log_p, mu_token)]
            alternative_weights = np.where(hit, 0.0, np.interp(np.log(np.maximum(probs, 1e-12)), log_p, mu_alternative))
        cells.append(np.column_stack([np.repeat(windows, alternatives.shape[1], axis=0), alternatives.reshape(-1)]))
        weights.append(alternative_weights.reshape(-1))
    return np.concatenate(cells), np.concatenate(weights)


def _gaussian_test(cells: np.ndarray, weights: np.ndarray, wm_args: WatermarkConfig) -> tuple[float, float]:
    """
    Z = sum_c a_c G_c / sqrt(var sum_c a_c^2) over distinct cells, the weights of cells the PRF hashes alike summed
    (one draw under the keys). G_c = (w_A g_A + w_B g_B) / |w| with g_k = Phi^-1(u_k) of the cell: key weights (1, 1)
    for textseal2 (G*), (mixing_alpha, 1 - mixing_alpha) for textseal. Without watermark the G_c are i.i.d. with mean 0
    and variance var (1 with the 53-bit PRF; the 13-bit PRF's mid-bin normals have their table's), so Z is N(0, 1).
    Returns (log10 p, Z).
    """
    if not len(weights):
        return 0.0, 0.0
    inputs = cells
    if wm_args.prf == "textseal":  # the 13-bit PRF hashes _weighted_sum(window) + _P2 * token, which windows can share
        windows, tokens = torch.from_numpy(cells[:, :-1]), torch.from_numpy(cells[:, -1])
        inputs = (_weighted_sum(windows) + _P2 * tokens).numpy()[:, None]
    _, first, inverse = np.unique(inputs, axis=0, return_index=True, return_inverse=True)
    cells, weights = cells[first], np.bincount(inverse.reshape(-1), weights=weights, minlength=len(first))
    if not weights.any():
        return 0.0, 0.0
    alpha = wm_args.mixing_alpha if wm_args.watermark_type == "textseal" else 0.5
    w, x, var = torch.from_numpy(cells[:, :-1]), torch.from_numpy(cells[:, -1:]), 1.0
    u_a, u_b = (keyed_uniform(w, x, key, wm_args.prf)[:, 0].numpy() for key in (wm_args.key_a, wm_args.key_b))
    if wm_args.prf == "textseal":  # mid-bin uniforms of the 13-bit PRF
        u_a, u_b = ((np.rint(u * _M) + 0.5) / _M for u in (u_a, u_b))
        var = float(np.mean(special.ndtri((np.arange(_M) + 0.5) / _M) ** 2))
    z = float(weights @ (alpha * special.ndtri(u_a) + (1 - alpha) * special.ndtri(u_b)))
    z /= math.sqrt(var * (alpha**2 + (1 - alpha) ** 2) * float(weights @ weights))
    return float(special.log_ndtr(-z)) / math.log(10), z


class TextSeal2Detector(WmDetector):
    """TextSeal2: score -log Phi(-G*), G* = (Phi^-1(u_A) + Phi^-1(u_B)) / sqrt 2, Exp(1) without watermark (Gamma test).
    With a model, detect() runs the centred test (centred_test)."""

    def score_tok(self, ngram_tokens, token_id):
        keys = [self.wm_args.key_a, self.wm_args.key_b]
        return copula_scores(torch.tensor([ngram_tokens]), torch.tensor([token_id]), keys, self.wm_args.prf).item()

    def score_keys(self, ngram_tokens, token_id):
        """(key A alone, key B alone): -log Phi(-G_k), each Exp(1) without watermark (public / private tests)."""
        w, x = torch.tensor([ngram_tokens]), torch.tensor([token_id])
        return tuple(copula_scores(w, x, [key], self.wm_args.prf).item() for key in (self.wm_args.key_a, self.wm_args.key_b))

    @staticmethod
    def fuse_keys(scores_by_key) -> np.ndarray:
        """Per-key scores (n, 2) -> score_tok's -log Phi(-G*), G* = (G_A + G_B) / sqrt 2, with G_k = -Phi^-1(exp(-s_k))."""
        gauss = -special.ndtri(np.exp(-np.asarray(scores_by_key, dtype=float).reshape(-1, 2)))
        return -special.log_ndtr(-gauss.sum(axis=1) / np.sqrt(2))

    def get_pvalue(self, score: float, ntoks: int, eps: float = 1e-200, alpha: float = None):
        return max(float(special.gammaincc(ntoks, score)), eps) if ntoks else 1.0

    def detect(
        self,
        text,
        scoring_method: str | None = None,
        prompt: str | None = None,
        enable_thinking: bool = False,
    ) -> dict:
        """
        Detect one text (a string or token ids) on the positions get_scores_by_t keeps (scoring_method, default
        wm_args'): the centred test with the model, else the Gamma test.
        With a chat/thinking reference model, prepends the assistant header with `<think>` closed by default (or the
        rendered `prompt` if provided; set `enable_thinking=True` when scoring a visible-reasoning trace).
        """
        token_ids = _token_ids(self.tokenizer, [text])[0]
        if self.model is not None:
            prefix_ids = _default_prefix_ids(self.tokenizer, prompt=prompt, enable_thinking=enable_thinking)
            return self.centred_test(token_ids, *_next_token_topk(self.model, token_ids, prefix_ids), scoring_method)
        sm = scoring_method or self.wm_args.scoring_method
        seen = set() if sm in ("v1", "v2") else None
        scores = self.get_scores_by_t([token_ids], scoring_method=sm, seen_windows=seen)[0]
        p_value = self.get_pvalue(float(sum(scores)), len(scores))
        return {"p_value": p_value, "log10_p_value": math.log10(p_value), "n_tokens": len(scores),
                "detected": p_value < 0.01, "method": "native"}

    def centred_test(self, token_ids: list[int], top_ids, top_probs, scoring_method: str | None = None) -> dict:
        """
        Centred test from the model's top-k next tokens and probabilities (n, k), row j for token j: the cells of the
        positions get_scores_by_t keeps, with race weights (_cells), Z ~ N(0, 1) without watermark (_gaussian_test).
        """
        sm = scoring_method or self.wm_args.scoring_method
        _, masks = self.get_scores_by_t([token_ids], scoring_method=sm, return_aux=True,
                                        seen_windows=set() if sm in ("v1", "v2") else None)
        ids, positions = np.asarray(token_ids, dtype=np.int64), self.ngram + np.flatnonzero(masks[0])
        cells = _cells(ids, top_ids, top_probs, self.ngram, positions, race=True) if len(positions) else ([], [])
        log10_p, z = _gaussian_test(*cells, self.wm_args)
        return {"p_value": 10**log10_p, "log10_p_value": log10_p, "z_score": z, "n_tokens": len(positions),
                "detected": 10**log10_p < 0.01, "method": "centred"}


class DistillationDetector:
    """
    Was a suspect model distilled from text watermarked with wm_config? One test over all of the suspect's answers.
    - textseal2, textseal: centred on a reference model that shares the teacher's tokenizer (reference_model, needed
      only here). This is essentially their usual detector (the same keyed uniforms), except for repeats: the cells of
      every scored position (_cells) are pooled over the answers instead of being deduplicated: a repeated (window,
      token) is one draw whose weight sums its occurrences, and the null variance counts them (_gaussian_test).
      With repeated_windows="skip" a window counts at its first use in each answer.
    - Other watermark types: the scheme's detector (build_detector) scores every answer, deduplicated by its
      scoring_method across all answers, and its get_pvalue tests the sum.
    """

    def __init__(self, tokenizer, wm_config: WatermarkConfig, reference_model: PreTrainedModel = None, top_k: int = 16):
        self.centred = wm_config.watermark_type in ("textseal2", "textseal")
        if self.centred and wm_config.key_a == wm_config.key_b:
            raise ValueError("distillation detection needs two different keys")
        self.tokenizer, self.wm_config, self.reference_model, self.top_k = tokenizer, wm_config, reference_model, top_k
        self.detector = None if self.centred else build_detector(tokenizer, wm_config)

    def detect(self, texts: list[str], prompts: list[str] = None, enable_thinking: bool = False) -> dict:
        """
        One test over all answers (generated text only). prompts, optional: each answer's prompt as rendered; the
        reference reads it first (with `<think>` closed when `enable_thinking=False`), and windows copied from it are
        not scored.
        """
        return self.detect_tokens(*self.reference_features(texts, prompts, enable_thinking=enable_thinking))

    def detect_model(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, prompts, generation=None) -> dict:
        """
        Ask a suspect model `prompts` (a list of strings, or {domain: list} for per-domain diagnostics) and test all of
        its answers at once. generation: distillation_audit.GenerationArgs (seeded sampling, system prompt). The
        suspect's chat template renders each prompt; the reference reads it rendered with the teacher's tokenizer.
        Returns detect()'s result over every answer, the answers, and per domain the test of its answers alone.
        """
        from textseal.watermarking import distillation_audit as audit

        generation = generation or audit.GenerationArgs()
        by_domain = prompts if isinstance(prompts, dict) else {"all": list(prompts)}
        answers = audit.generate_answers(model, tokenizer, by_domain, generation)
        name, system = audit.template_name(self.reference_model, self.tokenizer), generation.system_prompt
        features = {domain: self.reference_features(answers[domain], [
            audit.render_prompt(self.tokenizer, name, p, system, generation.enable_thinking) for p in ps],
            enable_thinking=generation.enable_thinking)
            for domain, ps in by_domain.items()}
        joint = [[x for f in features.values() for x in f[i]] for i in range(3)]
        report = {**self.detect_tokens(*joint), "answers": answers if isinstance(prompts, dict) else answers["all"]}
        if isinstance(prompts, dict):
            report["domains"] = {domain: self.detect_tokens(*f) for domain, f in features.items()}
        return report

    def reference_features(self, texts: list[str], prompts: list[str] = None, enable_thinking: bool = False) -> tuple:
        """detect_tokens inputs: answer and prompt token ids, and the reference's (top_ids, top_probs) per answer."""
        if isinstance(texts, str):
            raise TypeError("detect() takes the list of the suspect's answers")
        answers = _token_ids(self.tokenizer, texts)
        # Keep the caller's original prompt ids untouched for prompt-window filtering in detect_tokens().
        prompt_ids = _token_ids(self.tokenizer, prompts) if prompts is not None else [[] for _ in answers]
        if not (self.centred and self.reference_model is not None):
            return answers, [(None, None) for _ in answers], prompt_ids
        if prompts is not None:
            ref_prompts = [_close_unclosed_think(p) if isinstance(p, str) and not enable_thinking else p for p in prompts]
            ref_prefix_ids = _token_ids(self.tokenizer, ref_prompts)
        else:
            ref_prefix_ids = [[] for _ in answers]
        default_prefix = (
            _default_prefix_ids(self.tokenizer, prompt=None, enable_thinking=enable_thinking)
            if any(not p for p in ref_prefix_ids)
            else []
        )
        features = [
            _next_token_topk(self.reference_model, ids, p or default_prefix, self.top_k)
            for ids, p in zip(answers, ref_prefix_ids)
        ]
        return answers, features, prompt_ids

    def detect_tokens(self, answers, features=None, prompt_ids=None) -> dict:
        """detect() from token ids, reference features ((top_ids, top_probs) (n, k) per answer) and prompt ids."""
        if self.detector is not None:
            return self._scheme_test(answers, prompt_ids)
        ng, cells, n_tokens = self.wm_config.ngram, [], 0
        for ii, ids in enumerate(answers):
            ids, prompt = np.asarray(ids, dtype=np.int64), list(prompt_ids[ii]) if prompt_ids is not None else []
            seen, positions = {tuple(prompt[j:j + ng]) for j in range(len(prompt) - ng + 1)}, []
            for pos in range(ng, len(ids)):
                window = tuple(ids[pos - ng:pos].tolist())
                if window not in seen:
                    positions.append(pos)
                    if self.wm_config.repeated_windows == "skip":
                        seen.add(window)
            if positions:
                cells.append(_cells(ids, *(features[ii] if features else (None, None)), ng, np.array(positions)))
                n_tokens += len(positions)
        log10_p, z = _gaussian_test(*map(np.concatenate, zip(*cells)), self.wm_config) if cells else (0.0, 0.0)
        return {"p_value": 10**log10_p, "log10_p_value": log10_p, "z_score": z, "detected": 10**log10_p < 0.01,
                "n_texts": len(answers), "n_tokens": n_tokens}

    def _scheme_test(self, answers, prompt_ids=None) -> dict:
        """The scheme's own test over all answers; the dedup keys of the prompts (scoring_method) count as seen."""
        sm, k = self.wm_config.scoring_method, self.wm_config.ngram + (self.wm_config.scoring_method == "v2")
        seen = None
        if sm in ("v1", "v2"):
            seen = {tuple(p[j:j + k]) for p in prompt_ids or [] for j in range(len(p) - k + 1)}
        answers = [[int(t) for t in ids] for ids in answers]
        scores = self.detector.get_scores_by_t(answers, scoring_method=sm, seen_windows=seen)
        scores = [s for answer in scores for s in answer]
        p_value = float(self.detector.get_pvalue(float(np.sum(scores)), len(scores), 1e-200)) if scores else 1.0
        return {"p_value": p_value, "log10_p_value": math.log10(p_value), "detected": p_value < 0.01,
                "n_texts": len(answers), "n_tokens": len(scores)}

    def wmbasin_prompts(self, probe: WMBasinProbe, questions: list[str]) -> list[str]:
        """
        WM-Basin: questions in the teacher's format, as its paper renders them (wmbasin.render with the teacher's
        tokenizer and probe.system_prompt). The bank's keys, the clean models and the suspect are all asked this way.
        """
        if isinstance(questions, str):
            raise TypeError("questions: a list of strings")
        return wmbasin.render(self.tokenizer, questions, probe.system_prompt)

    def wmbasin_features(self, probe: WMBasinProbe, texts: list[str], prompts: list[str],
                         n_texts: int | None = None) -> "WMBasinFeatures":
        """
        WM-Basin's key-free features of a set of answers: the projected mean gradient of log p(answer | prompt) under
        the probe, read with the teacher's tokenizer, over at most n_texts answers (default: every answer that reaches
        probe.min_tokens), with the settings it depends on and the prompts' hashes. prompts: wmbasin_prompts() of
        each answer's question.
        """
        if isinstance(texts, str):
            raise TypeError("texts: a list of answers")
        if prompts is None or isinstance(prompts, str) or len(prompts) != len(texts):
            raise ValueError("prompts: one prompt per answer, from wmbasin_prompts()")
        settings = self._wmbasin_settings(probe)
        head, tail = settings["render_head"], settings["render_tail"]
        wrong = sum(not (p.startswith(head) and p.endswith(tail))
                    or wmbasin.formatted(p[len(head):len(p) - len(tail)], head, tail) for p in prompts)
        if wrong:
            raise ValueError(f"{wrong} prompts are not in the teacher's format or were rendered twice: render the "
                             "plain questions once with wmbasin_prompts()")
        vector, n = probe.gradient(self.tokenizer, texts, prompts, n_texts)
        return WMBasinFeatures(vector, len(texts), n, settings, sorted({wmbasin.prompt_hash(p) for p in prompts}))

    def detect_wmbasin(self, probe: WMBasinProbe, texts: list[str], prompts: list[str], bank: str, clean_pool,
                       n_directions: int = 100, allow_unchecked: bool = False) -> dict:
        """
        WM-Basin (arXiv:2610.37266) on a suspect's answers to questions outside the bank's: the rank of the true key
        (wm_config.secret_key) among the bank's K keys, p = rank / K, after removing the mean and the top
        n_directions directions of the clean models' vectors. Exact over a random true key when the suspect was not
        distilled from it; never below 1 / K. The bank, the clean pool and the prompts are checked before any work.

        Args:
            texts: the suspect's answers, each cut at its end of turn (wmbasin.end_of_turn).
            prompts: for each answer, its question in the teacher's format (wmbasin_prompts()).
            bank: a build_wmbasin_bank() file.
            clean_pool: clean models' vectors, from their answers to the bank prompts, more than n_directions + 1:
                wmbasin_features() results (checked: same settings as the bank, prompts among the bank's and not the
                suspect's), or an array (n, project_dim) or a glob of .npy files (unchecked: allow_unchecked=True).
            allow_unchecked: accept a bank or vectors that do not record some setting (older banks); the result lists
                those settings under "unchecked".
        """
        hashes = [wmbasin.prompt_hash(p) for p in prompts or []]
        self._wmbasin_reference(self._wmbasin_settings(probe), hashes, bank, clean_pool, n_directions, allow_unchecked)
        features = self.wmbasin_features(probe, texts, prompts)
        return self.detect_wmbasin_features(features, bank, clean_pool, n_directions, allow_unchecked)

    def detect_wmbasin_features(self, features: "WMBasinFeatures", bank: str, clean_pool, n_directions: int = 100,
                                allow_unchecked: bool = False) -> dict:
        """detect_wmbasin() from precomputed WMBasinFeatures."""
        hashes = features.prompt_hashes or (None if features.n_texts else [])  # None: answers without their prompts
        keys, vectors, pool, unchecked = self._wmbasin_reference(features.settings, hashes, bank, clean_pool,
                                                                 n_directions, allow_unchecked)
        report = {"n_texts": features.n_texts, "n_texts_read": features.n_texts_read,
                  "n_tokens": features.n_texts_read * int(features.settings.get("n_tokens") or 0)}
        if unchecked:
            report["unchecked"] = unchecked
        if features.n_texts_read == 0:
            return {"p_value": 1.0, "log10_p_value": 0.0, "z_score": 0.0, "detected": False, "rank": None,
                    "n_keys": len(keys), "n_directions": 0, **report}
        r = wmbasin.rank_test(features.gradient, vectors, keys, int(self.wm_config.secret_key), pool, n_directions)
        return {"p_value": r["p_value"], "log10_p_value": math.log10(r["p_value"]), "z_score": r["z_score"],
                "detected": r["p_value"] <= 0.01, "rank": r["rank"], "n_keys": r["n_keys"],
                "n_directions": r["n_directions"], **report}

    def build_wmbasin_bank(self, probe: WMBasinProbe, answers_by_key: dict, prompts: list[str], out: str = "bank.pt",
                           n_texts: int = 512) -> str:
        """
        WM-Basin's bank: the teacher's answers to the same bank prompts (wmbasin_prompts()), in the same order, under
        each key ({key: answers}: the true key wm_config.secret_key and the decoys), one vector per key from its first
        n_texts answers that reach probe.min_tokens (every key must reach as many), saved to `out` with the settings
        and the prompts' hashes. Returns `out`.
        """
        if int(self.wm_config.secret_key) not in {int(k) for k in answers_by_key}:
            raise ValueError(f"the true key {self.wm_config.secret_key} has no answers")
        collide = self._wmbasin_collisions(answers_by_key)
        if collide:
            raise ValueError(f"decoys {collide} share key A or key B with the true key")
        features = {int(k): self.wmbasin_features(probe, texts, prompts, n_texts)
                    for k, texts in answers_by_key.items()}
        used = {k: f.n_texts_read for k, f in features.items()}
        if min(used.values()) == 0 or len(set(used.values())) > 1:
            raise ValueError(f"every key needs the same number of answers with at least {probe.min_tokens} tokens (up "
                             f"to n_texts={n_texts}); answers used: {used}")
        first = next(iter(features.values()))
        vectors = torch.stack([torch.from_numpy(f.gradient).float() for f in features.values()])
        record = {"keys": list(features), "xi": vectors, "n_scored": list(used.values()), "n_texts": n_texts,
                  "prompt_hashes": first.prompt_hashes, "watermark": self._wmbasin_scheme(), **first.settings}
        torch.save(record, f"{out}.tmp")
        os.replace(f"{out}.tmp", out)
        return str(out)

    def _wmbasin_scheme(self) -> dict:
        """
        The watermark settings a bank is built for (its teacher's answers depend on them): the type, n-gram, method,
        PRF and repeated windows, the scheme's own settings (_WMBASIN_SCHEME, with the base watermark's for WaterMax)
        and, with two keys, the routing probability and key B's policy.
        """
        cfg = self.wm_config
        fields = ["watermark_type", "ngram", "method", "prf", "repeated_windows"]
        for kind in [cfg.watermark_type] + [cfg.base_watermark] * (cfg.watermark_type == "watermax"):
            fields += _WMBASIN_SCHEME.get("synthid" if kind.startswith("synthid") else kind, ())
        fields += ["mixing_alpha"] * cfg.key_routing
        fields += [("textgrain_key_b_offset" if cfg.watermark_type == "textgrain" else "secret_key_b")] * cfg.dual_key
        return {k: getattr(cfg, k) for k in dict.fromkeys(fields)}

    def _wmbasin_collisions(self, keys) -> list:
        """
        Decoys whose key pair (k, k + offset) shares a key with the true pair (dual-key schemes). textGrain: offset
        textgrain_key_b_offset, the true key B secret_key + offset; others: DUAL_KEY_OFFSET, the true key B key_b.
        """
        if not self.wm_config.dual_key:
            return []
        textgrain, key_a = self.wm_config.watermark_type == "textgrain", int(self.wm_config.key_a)
        offset = int(self.wm_config.textgrain_key_b_offset) if textgrain else DUAL_KEY_OFFSET
        true = {key_a, key_a + offset if textgrain else int(self.wm_config.key_b)}
        return sorted(int(k) for k in keys if int(k) != int(self.wm_config.secret_key)
                      and {int(k), int(k) + offset} & true)

    def _wmbasin_settings(self, probe: WMBasinProbe) -> dict:
        """The probe's settings (after loading it, so the projector is known), the teacher's tokenizer and format."""
        probe.load()
        head, tail = wmbasin.frame(self.tokenizer, probe.system_prompt)
        return {**probe.settings(), "tokenizer": getattr(self.tokenizer, "name_or_path", ""), "render_head": head,
                "render_tail": tail}

    def _wmbasin_reference(self, settings: dict, prompt_hashes, bank: str, clean_pool, n_directions: int,
                           allow_unchecked: bool) -> tuple:
        """
        The bank's keys and vectors, the clean pool and the settings left unchecked, after checking the bank against
        the settings, the suspect's prompts (prompt_hashes, None when its answers do not record them) against the
        bank's and the clean pool against both.
        """
        if bank is None or (clean_pool is None and n_directions > 0):
            raise ValueError("WM-Basin needs a bank (build_wmbasin_bank()) and the clean pool")
        keys, vectors, record = wmbasin.load_bank(bank)
        if int(self.wm_config.secret_key) not in keys:
            raise KeyError(f"the true key {self.wm_config.secret_key} is not in the bank ({len(keys)} keys)")
        collide = self._wmbasin_collisions(keys)
        if collide:
            raise ValueError(f"the bank's decoys {collide} share key A or key B with the true key")
        recorded, scheme = record.get("watermark"), self._wmbasin_scheme()
        if recorded is not None and any(scheme.get(k) != v for k, v in dict(recorded).items()):  # what it records
            raise ValueError(f"the bank was built for another watermark: {dict(recorded)}, not {scheme}")
        unchecked = [k for k in _WMBASIN_CHECKED if record.get(k) in ("", None) or settings.get(k) in ("", None)]
        unchecked += ["prompt_hashes"] * (not record.get("prompt_hashes"))
        unchecked += ["n_scored"] * (record.get("n_scored") is None)
        unchecked += ["watermark"] * (recorded is None)
        unchecked += [f"watermark.{k}" for k in scheme if recorded is not None and k not in recorded]
        unchecked += ["suspect_prompt_hashes"] * (prompt_hashes is None)
        suspect = set(prompt_hashes or [])
        if unchecked and not allow_unchecked:
            raise ValueError(f"the bank or the vector does not record {unchecked}: pass allow_unchecked=True to skip "
                             "these checks")
        drift = {k: (record[k], settings[k]) for k in _WMBASIN_CHECKED
                 if k not in unchecked and record[k] != settings[k]}
        if drift:
            hint = (" (ref_fingerprint: another adapter or adapter configuration, or a bank fingerprinted otherwise: "
                    "by another pipeline, or before the fingerprint covered the configuration)") * (
                "ref_fingerprint" in drift)
            raise ValueError(f"the bank was built with other settings: {drift}{hint}")
        used = record.get("n_scored")
        if used is not None and not isinstance(used, int) and len({int(n) for n in used}) > 1:
            raise ValueError("the bank's keys used different numbers of answers: rebuild it with build_wmbasin_bank()")
        shared = len(suspect & set(record.get("prompt_hashes") or []))
        if shared:
            raise ValueError(f"{shared} of the suspect's prompts are bank prompts: ask it other questions")
        if n_directions == 0:
            return keys, vectors, None, unchecked
        pool = clean_pool
        if isinstance(pool, str) or not (len(pool) and isinstance(pool[0], WMBasinFeatures)):
            if not allow_unchecked:
                raise ValueError("a clean pool given as an array or .npy files records no settings or prompts: pass "
                                 "wmbasin_features() results, or allow_unchecked=True")
            unchecked = [*unchecked, "clean_pool"]
        if isinstance(pool, str):
            files = sorted(glob.glob(pool))
            if not files:
                raise FileNotFoundError(f"no clean vectors match {pool!r}")
            pool = np.stack([np.load(f) for f in files])
        elif len(pool) and isinstance(pool[0], WMBasinFeatures):
            anonymous = [i for i, f in enumerate(pool) if not f.prompt_hashes]
            if anonymous:
                if not allow_unchecked:
                    raise ValueError(f"clean vectors {anonymous} record no prompt hashes: pass wmbasin_features() "
                                     "results of the bank prompts, or allow_unchecked=True")
                unchecked = [*unchecked, "clean_prompt_hashes"]
            for i, f in enumerate(pool):
                bad = {k: (record[k], f.settings.get(k)) for k in _WMBASIN_CHECKED
                       if k not in unchecked and record[k] != f.settings.get(k)}
                if bad:
                    raise ValueError(f"clean vector {i} was computed with other settings than the bank: {bad}")
                hashes = set(f.prompt_hashes or [])
                if record.get("prompt_hashes") and not hashes <= set(record["prompt_hashes"]):
                    raise ValueError(f"clean vector {i} was computed on prompts outside the bank's")
                if hashes & suspect:
                    raise ValueError(f"clean vector {i} was computed on the suspect's prompts")
            pool = np.stack([f.gradient for f in pool])
        pool = np.asarray(pool, dtype=np.float64)
        if pool.ndim != 2 or pool.shape[1] != vectors.shape[1] or pool.shape[0] <= n_directions + 1:
            raise ValueError(f"the clean pool must be (n, {vectors.shape[1]}) with n > n_directions + 1, "
                             f"not {pool.shape}")
        return keys, vectors, pool, unchecked


TextSealDistillationDetector = DistillationDetector


_WMBASIN_CHECKED = ("base_model", "ref_fingerprint", "tokenizer", "render_head", "render_tail", "n_tokens",
                    "min_tokens", "max_seq_length", "project_dim", "project_seed", "projector_backend",
                    "adam_precondition", "sign", "normalized", "clean_subtracted")  # bank and vector must agree
_WMBASIN_SCHEME = {  # each scheme's settings its teacher's answers depend on (beyond those of _wmbasin_scheme)
    "greenlist": ("gamma", "delta", "after_topp", "key_routing"), "morphmark": ("gamma", "k_morphmark", "p_0"),
    "dipmark": ("alpha",), "synthid": ("depth", "synthid_hash", "key_routing"), "textseal": ("mixing_alpha",),
    "textseal2": ("rho",), "automark": ("rho",),
    "textgrain": ("textgrain_beta", "textgrain_blocks", "textgrain_columns", "key_routing"),
    "watermax": ("base_watermark", "chunk_size", "num_drafts", "scoring_method"),
}


@dataclass
class WMBasinFeatures:
    """
    WM-Basin's key-free features of a set of answers (wmbasin_features): the projected mean gradient, the numbers of
    answers given and read, the settings it depends on and the prompts' hashes.
    """

    gradient: np.ndarray
    n_texts: int
    n_texts_read: int
    settings: dict
    prompt_hashes: list


class TextGrainDetector(WmDetector):
    """textGrain: score -log(1 - u) of the keyed cell (block of the token, column J), Exp(1) without watermark.
    With key_routing, scores of keys A (secret_key) and B (secret_key + textgrain_key_b_offset) are mixed by mixing_alpha."""

    def __init__(self, tokenizer: PreTrainedTokenizer, wm_args: WatermarkConfig, model: PreTrainedModel = None, **kwargs):
        super().__init__(tokenizer, wm_args, model, **kwargs)
        self.cfgs = [TextGrainConfig(key=key, h=wm_args.ngram, B=wm_args.textgrain_blocks, m=wm_args.textgrain_columns)
                     for key in (wm_args.secret_key, wm_args.secret_key + wm_args.textgrain_key_b_offset)]

    def score_keys(self, ngram_tokens, token_id):
        return tuple(score_pairs(torch.tensor([ngram_tokens]), torch.tensor([token_id]), cfg).item() for cfg in self.cfgs)

    def score_tok(self, ngram_tokens, token_id):
        if self.wm_args.key_routing:
            score_a, score_b = self.score_keys(ngram_tokens, token_id)
            return self.alpha * score_a + (1 - self.alpha) * score_b
        return self.score_keys(ngram_tokens, token_id)[0]

    def get_pvalue(self, score: float, ntoks: int, eps: float = 1e-200, alpha: float = None):
        if ntoks == 0:
            return 1.0
        a = self.alpha if alpha is None else alpha
        base_var = a**2 + (1 - a) ** 2
        return max(float(special.gammaincc(ntoks / base_var, score / base_var)), eps)


@dataclass
class LocalizedResult:
    global_pvalue: float
    localized_pvalue: float
    final_pvalue: float
    detected: bool
    region_start: int
    region_end: int
    n_tokens: int
    token_labels: list[int]


def localized_detect(
    text: str,
    tokenizer,
    wm_config: WatermarkConfig,
    model=None,
    min_length: int = 50,
    smoother_window: int = 20,
    smoother_threshold: float = 1.2,
) -> LocalizedResult:
    """Localized detection: adaptive ensemble of global, single-region, and
    multi-region tests with proper Bonferroni correction.

    Delegates to textseal.watermarking.localized_detection.adaptive_ensemble_detection,
    which implements the algorithm described in Section 3.3 of the TextSeal paper
    (geometric cover search + greedy multi-region extraction + min-of-strategies
    with flat Bonferroni-k).

    This function builds the dual-key fused scores and per-token entropy weights
    expected by the ensemble, then wraps the result back into the LocalizedResult
    dataclass that the demo consumes.
    """
    from textseal.watermarking.localized_detection import adaptive_ensemble_detection

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    alpha = wm_config.mixing_alpha
    base_var = alpha ** 2 + (1 - alpha) ** 2

    if len(token_ids) <= wm_config.ngram:
        return LocalizedResult(1.0, 1.0, 1.0, False, 0, 0, 0, [])

    # ---- Entropies (per token position) ----
    entropies = None
    if model is not None:
        tokens_t = torch.tensor([token_ids], device=next(model.parameters()).device)
        with torch.no_grad():
            logits = model(tokens_t).logits
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            entropies = (-(probs * log_probs).sum(dim=-1)).squeeze(0)[:-1].tolist()

    # ---- Dual-key fused scores at every scoring position (NO dedup here);
    # adaptive_ensemble_detection will dedup as part of Phase B verification. ----
    config_a = replace(wm_config, secret_key=wm_config.key_a)
    config_b = replace(wm_config, secret_key=wm_config.key_b)
    fused_scores: list[float] = []
    scored_entropies: list[float] = []
    start_pos = wm_config.ngram
    for pos in range(start_pos, len(token_ids)):
        ctx = token_ids[pos - wm_config.ngram:pos]
        tok = token_ids[pos]
        ctx_tensor = torch.tensor([ctx])
        r_a = score_listed_tokens(ctx_tensor, config_a, [tok])[0, 0]
        r_b = score_listed_tokens(ctx_tensor, config_b, [tok])[0, 0]
        fused_scores.append(alpha * _gumbel_score(r_a) + (1 - alpha) * _gumbel_score(r_b))
        if entropies is not None and (pos - 1) < len(entropies):
            scored_entropies.append(entropies[pos - 1])

    if not fused_scores:
        return LocalizedResult(1.0, 1.0, 1.0, False, 0, 0, 0, [])

    # ---- Entropy weights (normalized within sequence) — paper Eq. (4) ----
    weights = None
    if scored_entropies and len(scored_entropies) == len(fused_scores):
        e_min = min(scored_entropies)
        e_max = max(scored_entropies)
        if e_max - e_min < 1e-6:
            e_min, e_max = 0.0, 5.0
        weights = [
            TextSealDetector._entropy_weight(e, e_min, e_max) for e in scored_entropies
        ]

    # ---- Delegate to the full adaptive ensemble (Section 3.3 of the paper) ----
    # Pass the FULL token_ids so adaptive_ensemble_detection can dedup correctly:
    # by convention, scores[i] corresponds to tokens[i + ngram].
    result = adaptive_ensemble_detection(
        scores=fused_scores,
        alpha=0.01,
        min_length=min_length,
        null_mean=1.0,
        tokens=token_ids,
        ngram=wm_config.ngram,
        scoring_method=wm_config.scoring_method,
        weights=weights,
        hybrid_mode=True,
        enable_stage2=True,
        smoother_window=smoother_window,
        smoother_threshold=smoother_threshold,
        base_variance=base_var,
    )

    # ---- Re-emit best single-region [start, end) for the existing demo UI ----
    if result.regions:
        # regions = [(start, end, pvalue), ...]; pick the one with the lowest pvalue.
        best = min(result.regions, key=lambda r: r[2])
        region_start, region_end = int(best[0]), int(best[1])
    else:
        region_start, region_end = 0, 0

    return LocalizedResult(
        global_pvalue=float(result.global_pvalue),
        localized_pvalue=float(result.localized_pvalue),
        final_pvalue=float(result.final_pvalue),
        detected=bool(result.detection),
        region_start=region_start,
        region_end=region_end,
        n_tokens=len(fused_scores),
        token_labels=list(result.token_labels),
    )


def per_key_scores(detector, text) -> np.ndarray:
    """(n, 2) scores of `text` under key A and key B, on the positions the detector keeps."""
    sm = (getattr(detector, "wm_args", None) or detector.wm_config).scoring_method
    scores = detector.get_scores_by_t([text], scoring_method=sm, per_key=True,
                                      seen_windows=set() if sm in ("v1", "v2") else None)[0]
    return np.asarray(scores, dtype=float).reshape(-1, 2)


def text_channels(detector, text, eps: float = 1e-200) -> dict:
    """Public / private / fused p-values of `text` (see dual_key_channels)."""
    return dual_key_channels(detector, per_key_scores(detector, text), eps)


def fuse_key_scores(detector, scores_by_key) -> np.ndarray:
    """Fused per-token scores from per-key scores (n, 2): the detector's own fusion (TextSeal2: virtual key G*),
    else the alpha mix of TextSeal / key routing."""
    scores = np.asarray(scores_by_key, dtype=float).reshape(-1, 2)
    if hasattr(detector, "fuse_keys"):
        return detector.fuse_keys(scores)
    return detector.alpha * scores[:, 0] + (1 - detector.alpha) * scores[:, 1]


def dual_key_channels(detector, scores_by_key, eps: float = 1e-200) -> dict:
    """p-values of key A alone (public), key B alone (private) and their alpha mix (fused),
    from per-key scores of shape (n, 2) as returned by get_scores_by_t(..., per_key=True)."""
    scores = np.asarray(scores_by_key, dtype=float).reshape(-1, 2)
    n = len(scores)
    fused = fuse_key_scores(detector, scores)
    channels = {}
    for name, s, alpha in (("public", scores[:, 0], 1.0), ("private", scores[:, 1], 1.0), ("fused", fused, getattr(detector, "alpha", None))):
        p_value = detector.get_pvalue(float(np.sum(s)), n, eps, alpha=alpha)
        channels[name] = {"p_value": float(p_value), "score_sum": float(np.sum(s)), "n_tokens": n}
    return channels


def build_detector(
    tokenizer: PreTrainedTokenizer,
    wm_args: WatermarkConfig,
    model: PreTrainedModel = None
) -> WmDetector | TextSealDetector:
    """
    Build watermark detector based on configuration.
    
    Args:
        tokenizer: The tokenizer for the model
        wm_args: Watermark configuration containing all parameters
        model: Optional model (for compatibility)
        
    Returns:
        Appropriate detector instance based on watermark type
    """
    # For WaterMax, return base detector
    if wm_args.watermark_type == "watermax":
        wm_args = replace(wm_args, watermark_type=wm_args.base_watermark)
        return build_detector(tokenizer, wm_args, model)
        
    # replace sampling method
    if wm_args.watermark_type in ["greenlist", "dipmark", "morphmark"] or wm_args.watermark_type.startswith("synthid"):
        sampling_method = "binary" 
    elif wm_args.watermark_type in ["gumbelmax", "textseal", "textseal2", "automark", "textgrain", "none"]:
        sampling_method = "uniform"
    wm_args = replace(wm_args, method=sampling_method)
    
    # build detector
    if wm_args.watermark_type in ["greenlist", "dipmark", "morphmark"]:
        return GreenlistDetector(tokenizer, wm_args, model)
    elif wm_args.watermark_type in ("gumbelmax", "automark"):
        return GumbelmaxDetector(tokenizer, wm_args, model)
    elif wm_args.watermark_type == "textseal":
        return TextSealDetector(tokenizer, wm_args, model, wm_args.scoring_method)
    elif wm_args.watermark_type == "textseal2":
        return TextSeal2Detector(tokenizer, wm_args, model)
    elif wm_args.watermark_type == "textgrain":
        return TextGrainDetector(tokenizer, wm_args, model)
    elif wm_args.watermark_type.startswith("synthid"):
        weighted = "weighted" in wm_args.watermark_type
        return SynthidDetector(tokenizer, wm_args, model, weighted)
    elif wm_args.watermark_type == "none":
        return WmDetector(tokenizer, wm_args, model)
    else:
        raise ValueError(f"Unknown watermark type: {wm_args.watermark_type}")
