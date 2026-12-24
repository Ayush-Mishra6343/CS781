"""Sentence vectors from the frozen Phase 1 model.

Each sentence is tokenised on its own (no start or end token, at most 512
tokens; an empty sentence becomes one <unk> token) and run through the Phase 1
V1 model. The vector kept for a sentence is the model's final normalised state
at its last real token: the model reads left to right, so that position has
seen the whole sentence. The Phase 1 model is not trained in Phase 3, so the
vectors are computed once per split and cached; training the small context
model on top then takes seconds per epoch.
"""

import contextlib
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

MAX_SENTENCE_TOKENS = 512
# The notebooks ran 4 sentences at a time. Keeping the same batches keeps the
# half-precision arithmetic, and so the vectors, as close to theirs as possible.
FEATURE_BATCH_SIZE = 4
CACHE_VERSION = 1


def encode_sentence(tokenizer, sentence, max_tokens=MAX_SENTENCE_TOKENS):
    """Token ids for one sentence, and whether it had to be cut to max_tokens."""
    ids = tokenizer.encode(str(sentence), add_bos=False, add_eos=False) or [tokenizer.unk_token_id]
    return ids[:max_tokens], len(ids) > max_tokens


def final_states(backbone, input_ids):
    """The Phase 1 model's final normalised states, one per token. Its
    language-model output layer (25,000 scores per token) is skipped."""
    x = backbone.token_embedding(input_ids)
    for block in backbone.blocks:
        x, _ = block(x)
    return backbone.final_norm(x)


def autocast(device, amp):
    """bfloat16 mixed precision on a GPU that supports it (float16 otherwise), as
    in the notebooks; full precision on the CPU or when amp is False."""
    if not amp or device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.inference_mode()
def sentence_vectors(backbone, token_lists, device, pad_id, batch_size=FEATURE_BATCH_SIZE, amp=True):
    """One vector per sentence (float32, on the CPU), in input order."""
    backbone.eval()
    out = []
    for start in range(0, len(token_lists), batch_size):
        batch = token_lists[start:start + batch_size]
        lengths = torch.tensor([len(ids) for ids in batch], device=device)
        input_ids = pad_sequence([torch.tensor(ids, dtype=torch.long) for ids in batch],
                                 batch_first=True, padding_value=pad_id).to(device)
        # Padding goes after each sentence's last real token and the model only
        # looks backwards, so the padding never reaches the state we keep.
        with autocast(device, amp):
            states = final_states(backbone, input_ids)
        rows = torch.arange(len(batch), device=device)
        out.append(states[rows, lengths - 1].float().cpu())
    if not out:
        return torch.zeros(0, backbone.final_norm.weight.shape[0])
    return torch.cat(out)


def document_features(backbone, tokenizer, docs, device, batch_size=FEATURE_BATCH_SIZE, amp=True):
    """Adds "features" (a sentences x 768 tensor) to a copy of each document.
    The sentences of all documents are run in one stream, in document order."""
    token_lists, truncated = [], 0
    for doc in docs:
        for sentence in doc["sentences"]:
            ids, cut = encode_sentence(tokenizer, sentence)
            token_lists.append(ids)
            truncated += int(cut)
    vectors = sentence_vectors(backbone, token_lists, device, tokenizer.pad_token_id, batch_size, amp)
    result, pos = [], 0
    for doc in docs:
        n = len(doc["sentences"])
        result.append({**doc, "features": vectors[pos:pos + n].contiguous()})
        pos += n
    return result, truncated


def _cache_key(docs, base_checkpoint, amp, batch_size):
    """Changes whenever the sentences, the Phase 1 file or the settings change."""
    h = hashlib.sha256()
    for doc in docs:
        h.update(json.dumps([doc["id"], doc["sentences"]], ensure_ascii=False).encode("utf-8"))
    stat = Path(base_checkpoint).stat()
    return {"version": CACHE_VERSION, "sentences_sha256": h.hexdigest(),
            "base_checkpoint": Path(base_checkpoint).name, "base_checkpoint_bytes": stat.st_size,
            "base_checkpoint_changed": stat.st_mtime_ns,  # a retrained model has the same name and size
            "amp": bool(amp), "batch_size": int(batch_size), "max_tokens": MAX_SENTENCE_TOKENS}


def cached_document_features(cache_path, docs, base_checkpoint, get_backbone, tokenizer, device,
                             batch_size=FEATURE_BATCH_SIZE, amp=True, log=print):
    """document_features, saved to cache_path and reused while nothing changed.

    get_backbone() is only called when the vectors have to be computed, so a
    run that finds every split cached never loads the 95M-parameter model.
    """
    cache_path = Path(cache_path)
    key = _cache_key(docs, base_checkpoint, amp, batch_size)
    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        if saved.get("key") == key:
            return [{**doc, "features": feats} for doc, feats in zip(docs, saved["features"])]
        log(f"{cache_path.name}: inputs changed since it was cached; recomputing")
    result, truncated = document_features(get_backbone(), tokenizer, docs, device, batch_size, amp)
    n_sentences = sum(len(d["sentences"]) for d in docs)
    log(f"{cache_path.name}: {len(docs)} documents, {n_sentences} sentences, {truncated} cut at "
        f"{MAX_SENTENCE_TOKENS} tokens")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"key": key, "features": [d["features"] for d in result]}, cache_path)
    return result


def feature_loader(base_checkpoint, tokenizer_path, cache_dir, device, amp=True, log=print):
    """Returns load(docs_by_domain, split): the same documents with a "features"
    tensor each, cached as <cache_dir>/<domain>_<split>.pt (_fp32 added without amp).
    The Phase 1 model is loaded once, and only if some split isn't cached yet."""
    from src.common.bpe_tokenizer import load_tokenizer
    from src.phase_01.model import load_checkpoint

    tokenizer = load_tokenizer(tokenizer_path)
    held = {}

    def get_backbone():
        """Load the Phase 1 model on first use only (cached vectors don't need it)."""
        if "model" not in held:
            log(f"loading the Phase 1 model {Path(base_checkpoint).name} to compute sentence vectors")
            model, _, _ = load_checkpoint(base_checkpoint, device=device)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            held["model"] = model
        return held["model"]

    suffix = "" if amp else "_fp32"

    def load(docs_by_domain, split):
        """Sentence vectors for {domain: documents} of one split: read from the cache, or computed and cached."""
        return {domain: cached_document_features(Path(cache_dir) / f"{domain}_{split}{suffix}.pt", docs,
                                                 base_checkpoint, get_backbone, tokenizer, device,
                                                 amp=amp, log=log)
                for domain, docs in docs_by_domain.items()}

    return load
