"""
Reproduction driver for
"Dirichlet Is Not a Device: Synthetic Client Partitions Misstate the Cost of Federated Intrusion Detection in IoT".

The modules in src/ are the exact scripts that produced the reported numbers (comments are partly in Vietnamese).
This driver only calls them in the right order. All data and results live under one working directory, --base:

  <base>/02_data/parquet/...                 raw datasets converted to parquet (notebooks/01_data_setup_colab.ipynb)
  <base>/02_data/derived/data-v1.1/...       stage `build`   (src/p02_build.py)
  <base>/05_results/p03/eval-v1.1/samples/   stage `samples` (src/p03_eval_v11.py: fixed samples, <=400k rows, de-duplicated)
  <base>/05_results/p04/fl-v1.1/             stage `appendix-a2` (src/p04_fl.py: device-held-out / attack-family splits, Table 6)
  <base>/05_results/p04/fl-v1.2/             stage `appendix-a1` (src/p04b_fl_v12.py: random-row / single-cut splits, Table 5)
  <base>/05_results/p10/fl-v1.3/             stage `main`    (src/p10_fl_v13b.py: blocks T, M, L, B, P = 400 runs)
  <base>/05_results/p10/figures/             stage `figures` (src/p10_figures.py: Fig. 2, Fig. 3, Tables 1-3)

Examples
  python run_pipeline.py --base /path/to/work --stage build
  python run_pipeline.py --base /path/to/work --stage samples
  python run_pipeline.py --base /path/to/work --stage main --blocks T M L B P
  python run_pipeline.py --base /path/to/work --stage figures
Every stage skips work that is already on disk, so an interrupted run can be restarted with the same command.
"""
import argparse
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))

MAIN_VIEWS = ['iotdiad_flow_B', 'ton_iot']                                   # main text
APPENDIX_VIEWS = ['iotdiad_flow_B', 'iotdiad_packet_A', 'ton_iot', 'nbaiot']  # appendix A


def stage_build(base, args):
    import p02_build as B
    B.init(base)
    steps = [('IoT-DIAD packet', B.build_iotdiad_packet),   # must precede IoT-DIAD flow (device maps)
             ('IoT-DIAD flow', B.build_iotdiad_flow),
             ('ToN-IoT', B.build_ton_iot)]
    if args.with_appendix:
        steps.append(('N-BaIoT', B.build_nbaiot))
    for name, fn in steps:
        t0 = time.time()
        fn(force=args.force)
        B.say(f'{name}: {(time.time() - t0) / 60:.1f} min')
    B.say(B.client_report().to_string())


def stage_samples(base, args):
    import p03_eval_v11 as E
    E.init(base)
    views = APPENDIX_VIEWS if args.with_appendix else MAIN_VIEWS
    for v in views:
        d = E.build_sample(v, force=args.force)
        E.say(f'sample {v}: {d.height:,} rows')


def stage_appendix_a2(base, args):
    import p04_fl as F
    F.init(base)
    F.run_all()
    F.summary()


def stage_appendix_a1(base, args):
    import p04b_fl_v12 as G
    G.init(base)
    G.run_all()
    G.summary()


def stage_main(base, args):
    import p10_fl_v13b as T
    T.init(base)
    T.run_all(blocks=tuple(args.blocks))
    T.summary()


def stage_figures(base, args):
    import p10_figures as Q
    Q.init(base)
    Q.make_all()
    Q.lncs_tables()


STAGES = {'build': stage_build, 'samples': stage_samples, 'appendix-a1': stage_appendix_a1,
          'appendix-a2': stage_appendix_a2, 'main': stage_main, 'figures': stage_figures}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True, help='working directory holding 02_data/ and 05_results/')
    ap.add_argument('--stage', required=True, choices=list(STAGES))
    ap.add_argument('--blocks', nargs='+', default=['T', 'M', 'L', 'B', 'P'],
                    help='stage main: T = windows x partitions, M = FedProx/personalisation, L = larger MLP, '
                         'B = batch-norm controls, P = skip one-class personalisation')
    ap.add_argument('--with-appendix', action='store_true', help='also build N-BaIoT and packet-level samples')
    ap.add_argument('--force', action='store_true', help='rebuild derived data / samples even if present')
    args = ap.parse_args()
    base = str(pathlib.Path(args.base).resolve())
    try:
        STAGES[args.stage](base, args)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
