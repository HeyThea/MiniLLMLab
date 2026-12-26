"""Task templates shared by supervised training and recommendation inference."""

import ast

from ..encoding import encode_completion, encode_prompt, encode_text as encode_text

HEADER = (
    "Below is an instruction that describes a task, paired with an input that provides "
    "further context. Write a response that appropriately completes the request. \n\n"
    "### Instruction:\n"
)
REC_INSTRUCTION = "Can you predict the next possible item that the user may expect?"
TASK_NAMES = ("history_to_sid", "sid_to_title", "title_to_sid", "history_to_title")


def parse_history(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as error:
            raise ValueError("History must be a list of SID strings") from error
    if not isinstance(value, list) or any(not isinstance(sid, str) for sid in value):
        raise ValueError("History must be a list of SID strings")
    return list(value)


def wrap_prompt(instruction, content):
    return HEADER + instruction + "\n\n", f"### User Input: \n{content}\n\n### Response:\n"


def recommendation_prompt(history, style="shared"):
    history = ", ".join(parse_history(history))
    if style == "shared":
        content = (f"The user has interacted with items {history} in chronological order. "
                   "Can you predict the next possible item that the user may expect?")
    elif style == "legacy_eval":
        content = ("Can you predict the next possible item the user may expect, given the "
                   f"following chronological interaction history: {history}")
    else:
        raise ValueError(f"Unknown prompt style: {style}")
    return wrap_prompt(REC_INSTRUCTION, content)


def task_prompt(record):
    task = record["task"]
    if task == "history_to_sid":
        return recommendation_prompt(record["history"], "shared")
    if task == "history_to_title":
        content = (f"The user has sequentially interacted with items {', '.join(record['history'])}. "
                   "Can you recommend the next item for him? Tell me the title of the item")
        return wrap_prompt("Can you recommend the next item for the user based on their "
                           "interaction history?", content)
    if task == "title_to_sid":
        content = f"Which item has the title: {record['input']}?"
    elif task == "sid_to_title":
        content = f'What is the title of item "{record["input"]}"?'
    else:
        raise ValueError(f"Unknown training task: {task}")
    return wrap_prompt("Answer the question about item identification.", content)


def encode_record(tokenizer, record, cutoff):
    prompt = encode_prompt(tokenizer, task_prompt(record))
    return encode_completion(tokenizer, record, cutoff, prompt)
