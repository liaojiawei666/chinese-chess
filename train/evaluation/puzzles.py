DIFFICULTIES = ("easy", "medium", "hard")


def puzzle_move_limit(answer_moves: int) -> int:
    return min(2 * answer_moves, max(60, answer_moves + 10))


def difficulty_ranges(total: int):
    per_group, remainder = divmod(total, len(DIFFICULTIES))
    start = 0
    for index, level in enumerate(DIFFICULTIES):
        end = start + per_group + (index < remainder)
        yield level, slice(start, end)
        start = end
