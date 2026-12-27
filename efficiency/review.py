"""Score prepared applicant rows using the existing fitted pipeline."""

import numpy as np


def review_flags(pipeline, applicants, capacity, trees=None):
    """Return probabilities and flags in input order. Keep boundary ties together."""
    if not isinstance(capacity, int) or not 0 < capacity <= len(applicants):
        raise ValueError("Review capacity must be between 1 and the batch size")
    matrix = pipeline.named_steps["prep"].transform(applicants)
    booster = pipeline.named_steps["model"].booster_
    if trees is not None and not 1 <= trees <= booster.current_iteration():
        raise ValueError("Invalid tree count")
    scores = booster.predict(matrix, num_iteration=trees, num_threads=4)
    cutoff = np.partition(scores, -capacity)[-capacity]
    flags = scores >= cutoff
    if flags.sum() > capacity:
        flags = scores > cutoff
    return scores, flags
