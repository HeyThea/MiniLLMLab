"""Tokenizer-independent causal supervision and prompt masking."""

def encode_text(tokenizer, text, bos=False, eos=False):
    ids = list(tokenizer.encode(text))
    while ids and ids[0] == tokenizer.bos_token_id:
        ids.pop(0)
    while ids and ids[-1] == tokenizer.eos_token_id:
        ids.pop()
    if bos and tokenizer.bos_token_id is not None:
        ids.insert(0, tokenizer.bos_token_id)
    if eos and tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return ids


def encode_prompt(tokenizer, parts):
    return encode_text(tokenizer, parts[0], bos=True) + encode_text(tokenizer, parts[1])


def encode_completion(tokenizer, record, cutoff, prompt):
    """Truncate the encoded context while retaining the full supervised completion."""
    target = encode_text(tokenizer, record["target"] + "\n", eos=True)
    if not prompt or not target or len(target) >= cutoff:
        raise ValueError(f"Target is empty or cannot fit cutoff: {record['sample_id']}")
    # Keep every supervised token, and at least one preceding context token.
    prompt = prompt[-(cutoff - len(target)):]
    return {"input_ids": prompt + target, "attention_mask": [1] * (len(prompt) + len(target)),
            "labels": [-100] * len(prompt) + target, "task": record["task"],
            "sample_id": record["sample_id"]}
