"""Downloads the released subspaces and probes, and optionally more.

Usage:
  python scripts/fetch_release.py [--spliced-fleurs] [--decodes]
  python scripts/fetch_release.py --decodes --activations

``--decodes`` fetches the stored transcripts
and probe reads (about 1.6 GB) into ``$PI_DATA/work``, so that every scoring,
bootstrap, table and figure stage runs without a GPU; ``--activations`` adds
the probe and subspace activations (about 40 GB) for refitting.
"""

import argparse

from phonint import hub


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spliced-fleurs", action="store_true")
    ap.add_argument("--decodes", action="store_true")
    ap.add_argument("--activations", action="store_true")
    args = ap.parse_args()
    print(hub.fetch("subspaces"))
    if args.spliced_fleurs:
        print(hub.fetch("spliced_fleurs"))
    if args.decodes:
        skip = None if args.activations else ["*acts_*.pt", "*/acts/*"]
        print(hub.fetch("decodes", ignore=skip))


if __name__ == "__main__":
    main()
