"""Shared causal LM generation for text and constrained decoding."""

from .config import generation_metadata


def generate_tokens(model, tokenizer, prompts, device, *, max_new_tokens, generation=None,
                    **decoding):
    """Left-pad tokenized prompts and return continuations in generation order."""
    import torch

    if not prompts or not all(prompts):
        raise ValueError("Generation requires nonempty prompts")
    options = generation_metadata(model, generation)
    width = max(map(len, prompts))
    ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(tokens)) + tokens
                        for tokens in prompts], device=device)
    masks = torch.tensor([[0] * (width - len(tokens)) + [1] * len(tokens)
                          for tokens in prompts], device=device)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=ids, attention_mask=masks, do_sample=False, max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            **options, **decoding)
    return generated[:, width:]


def generate_text(model, tokenizer, tokens, device, *, max_new_tokens, generation=None):
    """Decode a single greedy text completion without the prompt."""
    continuation = generate_tokens(model, tokenizer, [tokens], device,
                                   max_new_tokens=max_new_tokens, generation=generation)
    return tokenizer.decode(continuation[0], skip_special_tokens=True).strip()
