import argparse
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", help="Example: figures/make_conformal_figures.py")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    script = (code / args.script).resolve()
    if not script.is_relative_to(code) or not script.is_file() or script.suffix != ".py":
        parser.error(f"Script not found under code/: {args.script}")
    folders = ("data_prep", "architectures", "evaluation", "figures",
               "evaluation/diagnostics", "evaluation/ablation", "evaluation/abstention")
    sys.path[:0] = list(dict.fromkeys(str(p) for p in (script.parent, code, *(code / f for f in folders))))
    sys.argv = [str(script), *args.args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
