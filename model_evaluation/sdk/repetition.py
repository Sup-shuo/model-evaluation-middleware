def repeated_tail(content):
    """Report three consecutive copies of an 8–2048 character suffix.

    Use the raw completion so an unfinished <think> is still diagnosable.
    Check each structured content block separately.
    """
    if isinstance(content, list):
        return any(repeated_tail(part[part["type"]]) for part in content)
    for width in range(8, min(2048, len(content) // 3) + 1):
        if content[-1] != content[-width - 1]:
            continue
        if content.endswith(content[-width:] * 3):
            return True
    return False
