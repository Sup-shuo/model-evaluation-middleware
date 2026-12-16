import re


def qformer_ids(processor, prompt, maximum, policy):
    tokenizer = processor.qformer_tokenizer
    original = tokenizer(prompt, verbose=False)["input_ids"]
    if len(original) <= maximum:
        return original, len(original)
    if policy != "balanced_options_at_native_limit":
        raise ValueError(
            f"Q-Former input needs {len(original)} positions, only {maximum} are available"
        )
    question, marker, rest = prompt.partition("\nOptions: ")
    options, separator, instruction = rest.rpartition("\nRespond directly,")
    choices = re.split(r"(?<=, )(?=[BCD]: )", options)
    if (
        not marker
        or not separator
        or len(choices) != 4
        or any(
            not choice.startswith(f"{letter}: ")
            for choice, letter in zip(choices, "ABCD")
        )
    ):
        raise ValueError(
            "Cannot allocate Q-Former positions while preserving all four option markers"
        )

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    prefix = [tokenizer.cls_token_id, *tokens(question + marker)]
    suffix = [*tokens(separator + instruction), tokenizer.sep_token_id]
    available = maximum - len(prefix) - len(suffix)
    quota, left_over = divmod(available, len(choices))
    if quota < 6:
        raise ValueError("Q-Former position budget cannot preserve all option labels")
    cropped = []
    for index, choice in enumerate(choices):
        budget = quota + (index < left_over)
        ids = tokens(choice)
        if len(ids) > budget:
            first = (budget + 1) // 2
            ids = ids[:first] + ids[-(budget - first) :]
        cropped.extend(ids)
    return [*prefix, *cropped, *suffix], len(original)
