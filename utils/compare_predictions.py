"""Compare a complete experimental rerun with the archived predictions.
Inputs: Reference and candidate ZIP archives or directories with 195 NPZ files each.
Outputs: CSV with per-run alignment and prediction agreement; non-zero exit status on differences.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyse_results import load_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--out', type=Path, default=Path('prediction_comparison.csv'))
    args = parser.parse_args()
    reference = load_predictions(args.reference)
    candidate = load_predictions(args.candidate)
    rows = []
    for run in sorted(reference):
        y, p, r = reference[run]
        yc, pc, rc = candidate[run]
        aligned = np.array_equal(y, yc) and np.array_equal(r, rc)
        differences = int(np.count_nonzero(p != pc)) if aligned else None
        rows.append(dict(run=run, n_reference=len(y), n_candidate=len(yc),
                         labels_and_records_match=aligned,
                         prediction_differences=differences,
                         agreement=(1-differences/len(y)) if aligned else None,
                         exact_match=aligned and differences == 0))
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    count = int(result.exact_match.sum())
    print(f'{count}/{len(result)} runs have identical saved arrays. Report: {args.out}')
    print('Matching label and record arrays do not establish individual heartbeat identity; beat indices were not archived.')
    return 0 if count == len(result) else 1


if __name__ == '__main__':
    raise SystemExit(main())
