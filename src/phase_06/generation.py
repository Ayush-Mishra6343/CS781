"""Greedy decoding for both Phase 6 stages, with the submitted run's two anti-repetition rules.

At every step the most likely next token wins, after two adjustments:
- repetition penalty: a token already written gets its score divided by the penalty
  (multiplied, if the score is negative), so repeats become less likely;
- no-repeat n-gram: a token that would repeat a 3-token sequence already written is banned.
Both are applied in one vectorised step; this gives exactly the scores of the original
token-by-token loop (the tests check it) with far fewer GPU round trips.
"""

import re

import torch


def apply_penalties(logits, generated, repetition_penalty, no_repeat_ngram_size):
    """Adjust the next-token scores in place, given the tokens written so far."""
    if repetition_penalty > 1.0 and generated:
        seen = torch.tensor(sorted(set(generated)), device=logits.device)
        scores = logits[seen]
        logits[seen] = torch.where(scores > 0, scores / repetition_penalty, scores * repetition_penalty)
    n = no_repeat_ngram_size
    if n > 0 and len(generated) >= n:
        prefix = tuple(generated[-(n - 1):])
        banned = {generated[i + n - 1] for i in range(len(generated) - n + 1)
                  if tuple(generated[i:i + n - 1]) == prefix}
        if banned:
            logits[torch.tensor(sorted(banned), device=logits.device)] = float("-inf")
    return logits


@torch.inference_mode()
def v1_generate(model, prompt_tokens, tokenizer, max_new_tokens=260, repetition_penalty=1.12, no_repeat_ngram_size=3):
    """Continue the prompt with a decoder-only model (V1), reusing the key/value cache."""
    device = next(model.parameters()).device
    logits, cache = model(torch.tensor([prompt_tokens], device=device), use_cache=True)
    next_logits = logits[0, -1].clone()
    generated = []
    for _ in range(max_new_tokens):
        apply_penalties(next_logits, generated, repetition_penalty, no_repeat_ngram_size)
        token = int(torch.argmax(next_logits))
        if token == tokenizer.eos_token_id:
            break
        generated.append(token)
        logits, cache = model(torch.tensor([[token]], device=device), past_key_values=cache, use_cache=True)
        next_logits = logits[0, -1].clone()
    return tokenizer.decode(generated).strip()


@torch.inference_mode()
def v2_generate(model, encoder_tokens, tokenizer, max_new_tokens=220, repetition_penalty=1.15, no_repeat_ngram_size=3):
    """Write a summary with the encoder-decoder (V2): read the judgment once, then decode from <s>."""
    device = next(model.parameters()).device
    encoded = model.encode(torch.tensor([encoder_tokens], device=device))
    token_in = torch.tensor([[tokenizer.bos_token_id]], device=device)
    cache, generated = None, []
    for _ in range(max_new_tokens):
        logits, cache = model.decode(token_in, encoder_output=encoded, past_key_values=cache, use_cache=True)
        next_logits = apply_penalties(logits[0, -1].clone(), generated, repetition_penalty, no_repeat_ngram_size)
        token = int(torch.argmax(next_logits))
        if token == tokenizer.eos_token_id:
            break
        generated.append(token)
        token_in = torch.tensor([[token]], device=device)
    return tokenizer.decode(generated).strip()


def trim_to_last_sentence(text, min_ratio=0.82):
    """Cut a trailing half-sentence, but only if that keeps at least 82% of the text."""
    ends = list(re.finditer(r"[.!?]\s+", text))
    if ends and ends[-1].end() / len(text) >= min_ratio:
        return text[:ends[-1].end()].strip()
    return text.strip()
