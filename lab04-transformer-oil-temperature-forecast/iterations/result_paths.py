"""Resolve Lab 04 artifacts stored directly in each iteration's result folder.

The submitted results are flat: for example, a LightGBM fold artifact is
``model-artifacts__lightgbm__fold_0.npz`` rather than being inside a
``model-artifacts/lightgbm/`` directory.  The older nested names are retained
as read-only fallbacks so the scripts also work with an unflattened checkout.
New files are always written at the top level of the result directory.
"""

from pathlib import Path


def result_file(
    result_dir: str | Path,
    category: str,
    *parts: str,
) -> Path:
    """Return the flat path for an artifact, accepting legacy nested results.

    Existing plain files take precedence (for example ``state_dual.pt``),
    followed by collision-safe flat names (``model-artifacts__tcn__fold_0.pt``)
    and the former nested layout.  For a new file, multi-part model artifacts
    use the collision-safe flat name; other outputs use their plain filename.
    """

    result_dir = Path(result_dir)
    parts = tuple(str(part) for part in parts)
    if not parts:
        raise ValueError("At least one relative result filename is required.")

    filename = parts[-1]
    encoded = "__".join((category, *parts))
    candidates = [result_dir / encoded]
    if len(parts) == 1:
        candidates.insert(0, result_dir / filename)
    # Support repositories produced before the results were flattened.
    legacy = result_dir / category / Path(*parts)
    candidates.append(legacy)
    for candidate in candidates:
        if candidate.exists():
            return candidate

    if category == "model-artifacts" and len(parts) > 1:
        return result_dir / encoded
    return result_dir / filename
