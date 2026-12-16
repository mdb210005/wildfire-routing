from pathlib import Path
import re


def project_root(script):
    folder = Path(script).resolve().parent
    for candidate in (folder, *folder.parents):
        if candidate.name.casefold() == "code":
            return candidate.parent
    return folder


def find_input(root, name, *folders, required=True):
    directories = [root / folder for folder in folders]
    if "code" in folders:
        directories.insert(0, root / "code" / "data_prep")
    directories.append(root)
    for directory in directories:
        exact = directory / name
        if exact.is_file():
            return exact
    path = Path(name)
    pattern = re.compile(
        rf"{re.escape(path.stem)}\s*\(\d+\){re.escape(path.suffix)}",
        re.IGNORECASE,
    )
    matches = [p for directory in directories if directory.is_dir()
               for p in directory.iterdir() if p.is_file() and pattern.fullmatch(p.name)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Multiple copies of {name}. Keep the intended copy under the plain filename: {matches}")
    if required:
        raise FileNotFoundError(f"Missing {name}; searched {', '.join(str(p) for p in directories)}")
    return None


def project_directory(root, name):
    """Look for the folder at the repo root first, then under data/."""
    organized = root / "data" / name
    flat = root / name
    if flat.is_dir():
        return flat
    return organized if organized.is_dir() else flat