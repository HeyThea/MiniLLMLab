"""Separate SID token placement from actual embedding-row initialization."""

import hashlib


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def extend_sid(model, tokenizer, catalog, layout="all_new", standard_deviation=0.02):
    original_rows = model.get_input_embeddings().weight.shape[0]
    original_length = len(tokenizer)
    original_hash = tensor_digest(model.get_input_embeddings().weight)
    if any(token in tokenizer.get_vocab() for token in catalog.tokens):
        raise ValueError("Training initialization requires a base tokenizer without SID tokens")
    reserved = []
    if layout == "all_new" and original_length < original_rows:
        reserved = [f"<|reserved_sid_row_{position}|>"
                    for position in range(original_length, original_rows)]
        if tokenizer.add_special_tokens({"additional_special_tokens": reserved}) != len(reserved):
            raise ValueError("Reserved row token collision")
    elif layout not in ("all_new", "reuse"):
        raise ValueError(f"Unknown layout {layout}")
    if tokenizer.add_tokens(catalog.tokens) != len(catalog.tokens):
        raise ValueError("SID token collision")
    mapping = {token: tokenizer.convert_tokens_to_ids(token) for token in catalog.tokens}
    # Never shrink the base embedding table in the reuse scheme.
    # Resize performs the normal initialization; do not overwrite its result.
    initializer_range = model.config.initializer_range
    model.config.initializer_range = standard_deviation
    try:
        model.resize_token_embeddings(max(original_rows, len(tokenizer)), mean_resizing=False)
    finally:
        model.config.initializer_range = initializer_range
    weight = model.get_input_embeddings().weight
    new_ids = sorted(value for value in mapping.values() if value >= original_rows)
    preserved = tensor_digest(weight[:original_rows])
    if preserved != original_hash:
        raise ValueError("Base embedding rows changed during SID initialization")
    vectors = weight[sorted(mapping.values())].detach().float()
    return {
        "layout": layout, "initialization": "independent normal",
        "requested_standard_deviation": standard_deviation,
        "original_tokenizer_length": original_length, "original_embedding_rows": original_rows,
        "reserved_tokens_added": len(reserved), "sid_tokens_added": len(mapping),
        "reused_embedding_rows": len(mapping) - len(new_ids), "new_embedding_rows": len(new_ids),
        "final_tokenizer_length": len(tokenizer), "final_embedding_rows": weight.shape[0],
        "sid_token_ids": mapping, "base_embedding_rows_preserved": True,
        "base_embedding_sha256": original_hash, "sid_embedding_sha256": tensor_digest(vectors),
        "observed_sid_mean": vectors.mean().item(),
        "observed_sid_standard_deviation": vectors.std().item(),
        "input_output_embeddings_tied": weight.data_ptr() == model.get_output_embeddings().weight.data_ptr(),
    }
