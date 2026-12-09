"""
run_pipeline.py — reproduce the results of
"Dirichlet Is Not a Device: Synthetic Client Partitions Misstate the Cost of
Federated Intrusion Detection in IoT" (manuscript v1.8).

Stages
  figures  Figures 2-4, Tables 1-3, numbers quoted in the text, run counts.
           Reads 05_results/p10/fl-v1.3 and fl-v1.4 only; no retraining (about 1 min, CPU).
  fl13     fl-v1.3: blocks T (forward-chaining windows), M (FedProx, fine-tuning, FedBN), L (larger MLP).
  fl13b    fl-v1.3b: blocks B (batch normalisation on both sides) and P (personalisation, skip one-class clients).
  alpha    fl-v1.4: blocks A (Dirichlet alpha sweep) and X (alpha matched to the label skew of device clients).
  all      fl13, fl13b, alpha, then figures.

The training stages need the preprocessed samples under 05_results/p03/eval-v1.1/samples/,
built from the public datasets as described in README.md (datasets are not redistributed).
All runs are resumable: a run whose run_id is already in results.csv is skipped.

Usage
  python run_pipeline.py --stage figures
  python run_pipeline.py --stage fl13 --blocks T
  python run_pipeline.py --stage all --base /path/to/repo
"""
import argparse
import importlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SCRIPTS = ROOT / '04_scripts'

DEFAULT_BLOCKS = {
    'fl13': ['T', 'M', 'L'],
    'fl13b': ['B', 'P'],
    'alpha': ['A', 'X'],
}
MODULE = {'fl13': 'p10_fl_v13', 'fl13b': 'p10_fl_v13b', 'alpha': 'p10_fl_v14'}


def _import(name):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(name)


def run_training(stage, base, blocks):
    mod = _import(MODULE[stage])
    mod.init(base)
    blocks = blocks or DEFAULT_BLOCKS[stage]
    print(f'[{stage}] {MODULE[stage]}: blocks {blocks}')
    # fl-v1.3 and fl-v1.3b take run_all(blocks=[...]); fl-v1.4 is called the same way
    # (check against notebook 06c_P10_fl_v14.ipynb if its signature differs).
    mod.run_all(blocks=blocks)
    if hasattr(mod, 'summary'):
        mod.summary()


def run_figures(base):
    q = _import('p10_figures')
    q.init(base)
    q.make_all()
    q.lncs_tables()
    print('Outputs in', q.P['OUT'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=['figures', 'fl13', 'fl13b', 'alpha', 'all'])
    ap.add_argument('--blocks', nargs='*', help='subset of blocks for a training stage, e.g. --blocks T M')
    ap.add_argument('--base', default=str(ROOT), help='folder that contains 05_results/ (default: repository root)')
    a = ap.parse_args(argv)
    base = str(pathlib.Path(a.base).resolve())
    if a.stage == 'figures':
        run_figures(base)
    elif a.stage == 'all':
        for s in ('fl13', 'fl13b', 'alpha'):
            run_training(s, base, None)
        run_figures(base)
    else:
        run_training(a.stage, base, a.blocks)


if __name__ == '__main__':
    main()
