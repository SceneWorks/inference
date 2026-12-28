"""Labels of the Mac that runs an MLX Glimmer proof, for the `glimmer_mac` choice of real-weights.yml.

The plan never holds the choice: the release check rebuilds the plan from the request alone.
"""
INPUT = 'glimmer_mac'
ANY = 'any'
CV_VALIDATION = 'cv-validation'
# Two Macs carry `cv-validation`. Only one of them also carries `nax`.
LABELS = ('nax', CV_VALIDATION)


def labels(planned, choice):
    """The planned labels, plus the missing ones of LABELS when the dispatch asks for that Mac."""
    if choice in ('', ANY):
        return list(planned)
    if choice != CV_VALIDATION:
        raise ValueError(f'{INPUT} must be {ANY} or {CV_VALIDATION}')
    if 'macOS' not in planned:
        raise ValueError(f'{INPUT} applies to MLX proofs only')
    return [*planned, *(name for name in LABELS if name not in planned)]
