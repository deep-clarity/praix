from praix.compact import MARK, cleared, is_result, text_of, user_turn


def clear_old(turns, keep=2):
    results = [i for i, turn in enumerate(turns) if is_result(turn)]
    old = results[:len(results) - keep]
    smaller = list(turns)
    for i in old:
        text = text_of(turns[i])
        if len(text) >= 600 and MARK not in text:
            smaller[i] = user_turn(cleared(text))
    return smaller
