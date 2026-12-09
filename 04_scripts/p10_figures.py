"""
P10 — p10_figures.py  (notebook 07_P10_figures) · 13/11/2026; thêm fig4 (fl-v1.4) 20/11/2026
Vẽ hình và xuất bảng cho bài P10 từ kết quả fl-v1.3 + fl-v1.3b (05_results/p10/fl-v1.3/).
Không huấn luyện lại; chỉ đọc results.csv và diagnostics.csv.

Đầu ra (05_results/p10/figures/):
  fig2_gap_by_window.pdf     ΔAUC (dir0.5 − natural) theo cửa sổ; MLP và MLP-BN; iid − natural (mờ); 2 panel
  fig3_device_fpr.pdf        FPR p90 theo thiết bị (gộp 3 cửa sổ) cho central, natural, iid, dir0.5, dir0.1; 2 panel
  tab1_clients.{csv,tex}     thống kê client theo phân hoạch
  tab2_windows.{csv,tex}     cửa sổ test: thời điểm, độ dài, tỷ lệ tấn công, % dòng thiết bị chưa thấy
  tab3_methods.{csv,tex}     phương pháp × dataset (q = 0,7): Δ so với natural, gap closure, gap khi cả hai phía dùng phương pháp
  fig4_alpha_sweep.pdf       ΔAUC và ΔFPR p90 theo thiết bị (dirα − natural, gộp 3 cửa sổ) theo α; α hiệu chỉnh (fl-v1.4)
  fig4_data.csv              số liệu của hình 4, kèm α hiệu chỉnh
  run_counts.csv             số lần huấn luyện thực tế (để ghi trong abstract)
  numbers_for_text.csv       các con số dùng trong văn bản (gộp 3 cửa sổ), có KTC
Mọi KTC: t 95% trên Δ ghép cặp theo seed; "gộp" = trung bình Δ của mỗi seed qua các cửa sổ, rồi KTC qua seed.
"""
import pathlib
import numpy as np
import pandas as pd

RES_VERSION = 'fl-v1.3'
VIEWS = {'iotdiad_flow_B': 'IoT-DIAD (flow)', 'ton_iot': 'ToN-IoT'}
PARTS = ['central', 'natural', 'iid', 'dir0.5', 'dir0.1']
LABEL = {'central': 'Centralised', 'natural': 'Device (natural)', 'iid': 'IID', 'dir0.5': r'Dirichlet $\alpha$=0.5',
         'dir0.1': r'Dirichlet $\alpha$=0.1'}
# Okabe–Ito (an toàn cho người mù màu), dùng chung mọi hình
COLOR = {'central': '#000000', 'natural': '#D55E00', 'iid': '#56B4E9', 'dir0.5': '#0072B2', 'dir0.1': '#009E73',
         'mlp': '#0072B2', 'bn': '#E69F00'}
P = {}
ALPHAS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 5.0]   # fl-v1.4 khối A (+ 0.1, 0.5 từ khối T)

def init(base):
    P['IN'] = pathlib.Path(f'{base}/05_results/p10/{RES_VERSION}')
    P['IN14'] = pathlib.Path(f'{base}/05_results/p10/fl-v1.4')
    P['OUT'] = pathlib.Path(f'{base}/05_results/p10/figures')
    P['OUT'].mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(P['IN'] / 'results.csv')
    n_err = r['note'].fillna('').str.contains('LỖI').sum()
    P['R'] = r[~r['note'].fillna('').str.contains('LỖI')].copy()
    P['D'] = pd.read_csv(P['IN'] / 'diagnostics.csv').drop_duplicates(['view', 'cut', 'seed'])
    print(f'Đọc {len(r)} dòng kết quả ({n_err} dòng lỗi bị loại); đầu ra {P["OUT"]}')
    return P

# ---------------------------------------------------------------- thống kê
def _ci(d):
    from scipy import stats
    d = pd.Series(d).dropna()
    if len(d) < 2:
        return dict(n=len(d), mean=d.mean() if len(d) else np.nan, lo=np.nan, hi=np.nan)
    se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.975, len(d) - 1)
    return dict(n=len(d), mean=d.mean(), lo=d.mean() - t * se, hi=d.mean() + t * se)

def paired(v, a, b, metric='auc', cut=None):
    """Δ = a − b ghép cặp theo seed; cut=None → gộp các cửa sổ có cả a và b."""
    s = P['R'][P['R']['view'] == v]
    w = s.pivot_table(index=['seed', 'cut'], columns='partition', values=metric)
    if a not in w or b not in w:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, cuts='')
    d = (w[a] - w[b]).dropna()
    if cut is not None:
        d = d.xs(cut, level='cut')
        out = _ci(d); out['cuts'] = f'{cut:g}'
        return out
    cuts = sorted(d.index.get_level_values('cut').unique())
    out = _ci(d.groupby(level='seed').mean()); out['cuts'] = '+'.join(f'{c:g}' for c in cuts)
    return out

def level(v, part, metric, cut=None):
    """Mức trung bình (gộp cửa sổ theo seed nếu cut=None) kèm KTC qua seed."""
    s = P['R'][(P['R']['view'] == v) & (P['R']['partition'] == part)]
    if cut is not None:
        s = s[s['cut'] == cut]
    return _ci(s.groupby('seed')[metric].mean())

# ---------------------------------------------------------------- hình
def _style():
    import matplotlib as mpl
    mpl.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                         'legend.fontsize': 7, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150})

def fig2():
    import matplotlib.pyplot as plt
    _style()
    cuts = sorted(P['R']['cut'].unique())
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.2), sharey=False)
    series = [('dir0.5', 'natural', r'Dir($\alpha$=0.5) $-$ device, MLP', COLOR['mlp'], '-', 1.0),
              ('dir0.5_bnavg', 'natural_bnavg', r'Dir($\alpha$=0.5) $-$ device, MLP+BN', COLOR['bn'], '-', 1.0),
              ('iid', 'natural', r'IID $-$ device, MLP', COLOR['iid'], ':', 0.8)]
    rows = []
    for ax, (v, name) in zip(axes, VIEWS.items()):
        for k, (a, b, lab, col, ls, alpha) in enumerate(series):
            xs, ms, lo, hi = [], [], [], []
            for i, c in enumerate(cuts):
                r = paired(v, a, b, 'auc', cut=c)
                if r['n'] == 0 or np.isnan(r['mean']):
                    continue
                xs.append(i + (k - 1) * 0.08); ms.append(r['mean']); lo.append(r['mean'] - r['lo']); hi.append(r['hi'] - r['mean'])
                rows.append({'view': v, 'cut': c, 'contrast': f'{a} − {b}', **{kk: r[kk] for kk in ('n', 'mean', 'lo', 'hi')}})
            if xs:
                ax.errorbar(xs, ms, yerr=[lo, hi], color=col, ls=ls, marker='o', ms=3, lw=1.1, capsize=2, alpha=alpha,
                            label=lab)
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_xticks(range(len(cuts))); ax.set_xticklabels([f'{int(c * 100)}%' for c in cuts])
        ax.set_xlabel('Training cut (test = next 20%)'); ax.set_title(name)
    axes[0].set_ylabel(r'$\Delta$AUC (synthetic $-$ device)')
    h, l = axes[0].get_legend_handles_labels()
    if not h:
        h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(P['OUT'] / 'fig2_gap_by_window.pdf', bbox_inches='tight'); fig.savefig(P['OUT'] / 'fig2_gap_by_window.png', dpi=300, bbox_inches='tight')
    pd.DataFrame(rows).round(4).to_csv(P['OUT'] / 'fig2_data.csv', index=False)
    plt.close(fig)

def fig3():
    import matplotlib.pyplot as plt
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.9), sharex=True)
    rows = []
    t = P['R'][P['R']['partition'].isin(PARTS)]
    cuts = sorted(t['cut'].unique())
    for ax, (v, name) in zip(axes, VIEWS.items()):
        for j, part in enumerate(PARTS):
            r = level(v, part, 'fpr_client_p90')       # gộp 3 cửa sổ
            rows.append({'view': v, 'partition': part, **{k: r[k] for k in ('n', 'mean', 'lo', 'hi')}})
            if np.isnan(r['mean']):
                continue
            y = len(PARTS) - 1 - j
            ax.errorbar([r['mean']], [y], xerr=[[r['mean'] - r['lo']], [r['hi'] - r['mean']]], fmt='o', ms=3.5,
                        color=COLOR[part], capsize=2, lw=1.1)
        ax.set_yticks(range(len(PARTS))); ax.set_yticklabels([LABEL[p] for p in PARTS[::-1]] if ax is axes[0] else [])
        ax.set_ylim(-0.5, len(PARTS) - 0.5); ax.set_xlim(0, 1.02); ax.set_xlabel('Per-device FPR, 90th percentile'); ax.set_title(name)
        ax.grid(axis='x', color='0.9', lw=0.5)
    fig.tight_layout()
    fig.savefig(P['OUT'] / 'fig3_device_fpr.pdf', bbox_inches='tight'); fig.savefig(P['OUT'] / 'fig3_device_fpr.png', dpi=300, bbox_inches='tight')
    pd.DataFrame(rows).round(4).assign(cuts='+'.join(f'{c:g}' for c in cuts)).to_csv(P['OUT'] / 'fig3_data.csv', index=False)
    plt.close(fig)

def _matched(v, metric, target):
    """Δ (dir α hiệu chỉnh − natural), mỗi cửa sổ dùng α riêng (alpha_matched.csv); gộp theo seed rồi KTC."""
    m = pd.read_csv(P['IN14'] / 'alpha_matched.csv')
    m = m[(m['view'] == v) & (m['target'] == target)]
    s = P['R'][P['R']['view'] == v]
    w = s.pivot_table(index=['seed', 'cut'], columns='partition', values=metric)
    parts = []
    for _, r in m.iterrows():
        if r['job'] in w and 'natural' in w:
            d = (w[r['job']] - w['natural']).dropna()
            d = d[d.index.get_level_values('cut') == r['cut']]
            parts.append(d)
    if not parts:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan), []
    d = pd.concat(parts)
    return _ci(d.groupby(level='seed').mean()), list(m['alpha'])

def fig4(metrics=(('auc', r'$\Delta$AUC'), ('fpr_client_p90', r'$\Delta$ per-device FPR p90'))):
    """Quét α (fl-v1.4): đường Δ(dirα − natural) gộp 3 cửa sổ, dải KTC 95%; α hiệu chỉnh theo lệch nhãn."""
    import matplotlib.pyplot as plt
    _style()
    if not (P['IN14'] / 'alpha_matched.csv').exists():
        print('Bỏ qua fig4: chưa có fl-v1.4'); return None
    fig, axes = plt.subplots(len(metrics), 2, figsize=(4.8, 3.5), sharex=True)
    rows = []
    mk = {'oc': ('^', '#CC79A7', 'matched: one-class clients'), 'sd': ('s', '#E69F00', 'matched: SD of attack rate')}
    for j, (v, name) in enumerate(VIEWS.items()):
        for i, (m, ylab) in enumerate(metrics):
            ax = axes[i][j]
            xs, ms, lo, hi = [], [], [], []
            for a in ALPHAS:
                r = paired(v, f'dir{a:g}', 'natural', m)
                rows.append({'view': v, 'metric': m, 'alpha': a, 'kind': 'sweep', **{k: r[k] for k in ('n', 'mean', 'lo', 'hi')}})
                if r['n'] and np.isfinite(r['mean']):
                    xs.append(a); ms.append(r['mean']); lo.append(r['lo']); hi.append(r['hi'])
            ax.fill_between(xs, lo, hi, color=COLOR['dir0.5'], alpha=0.18, lw=0)
            ax.plot(xs, ms, 'o-', color=COLOR['dir0.5'], ms=2.8, lw=1.1, label=r'Dirichlet($\alpha$) $-$ device')
            for tag, (mark, col, lab) in mk.items():
                r, al = _matched(v, m, tag)
                if r['n'] and np.isfinite(r['mean']):
                    x = float(np.exp(np.mean(np.log(al))))
                    ax.errorbar([x], [r['mean']], yerr=[[r['mean'] - r['lo']], [r['hi'] - r['mean']]], fmt=mark, ms=4,
                                color=col, capsize=2, lw=1.0, label=lab)
                    rows.append({'view': v, 'metric': m, 'alpha': round(x, 3), 'kind': f'matched_{tag}',
                                 'alphas_by_cut': ';'.join(f'{a:g}' for a in al), **{k: r[k] for k in ('n', 'mean', 'lo', 'hi')}})
            ax.axhline(0, color='0.6', lw=0.6); ax.set_xscale('log')
            ax.set_xticks([0.05, 0.1, 0.3, 1, 5]); ax.set_xticklabels(['0.05', '0.1', '0.3', '1', '5'])
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == len(metrics) - 1:
                ax.set_xlabel(r'Dirichlet $\alpha$ (log scale)')
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(P['OUT'] / 'fig4_alpha_sweep.pdf', bbox_inches='tight'); fig.savefig(P['OUT'] / 'fig4_alpha_sweep.png', dpi=300, bbox_inches='tight')
    out = pd.DataFrame(rows).round(4)
    out.to_csv(P['OUT'] / 'fig4_data.csv', index=False)
    plt.close(fig)
    return out

# ---------------------------------------------------------------- bảng
def _tex(df, path, caption, label, colfmt=None):
    def esc(x):
        x = '' if pd.isna(x) else str(x)
        x = x.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&')
        return x.replace('α', r'$\alpha$').replace('Δ', r'$\Delta$').replace('−', '$-$').replace('μ', r'$\mu$')
    cols = df.columns
    colfmt = colfmt or ('l' * 2 + 'r' * (len(cols) - 2))
    lines = [r'\begin{table}[t]', r'\centering', rf'\caption{{{caption}}}', rf'\label{{{label}}}', r'\scriptsize',
             rf'\begin{{tabular}}{{{colfmt}}}', r'\toprule', ' & '.join(esc(c) for c in cols) + r' \\', r'\midrule']
    for _, row in df.iterrows():
        lines.append(' & '.join(esc(x) for x in row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    pathlib.Path(path).write_text('\n'.join(lines))   # cần \usepackage{booktabs}

def tab1():
    r = P['R'][P['R']['partition'].isin(['natural', 'iid', 'dir0.5', 'dir0.1'])]
    g = (r.groupby(['view', 'partition'])[['n_clients', 'client_size_cv', 'client_posrate_sd', 'clients_one_class']]
         .mean().round(2).reset_index())
    d = P['D'].groupby('view')[['n_train_devices', 'n_oneclass_devices']].mean().round(0).reset_index()
    g = g.merge(d, on='view', how='left')
    g['view'] = g['view'].map(VIEWS); g['partition'] = g['partition'].map(lambda p: LABEL[p].replace('$\\alpha$', 'α'))
    g.columns = ['Dataset', 'Partition', 'Clients K', 'Size CV', 'SD of attack rate', 'One-class clients',
                 'Train devices', 'One-class devices']
    g.to_csv(P['OUT'] / 'tab1_clients.csv', index=False)
    _tex(g, P['OUT'] / 'tab1_clients.tex', 'Client heterogeneity per partition (mean over windows and seeds).', 'tab:clients')
    return g

def tab2():
    d = P['D'].copy()
    s = d['note'].str.extract(r'cut=(?P<start>.+?) → (?P<end>.+)$')
    d['start'] = pd.to_datetime(s['start'], errors='coerce', format='mixed'); d['end'] = pd.to_datetime(s['end'], errors='coerce', format='mixed')
    g = d.groupby(['view', 'cut']).agg(start=('start', 'first'), end=('end', 'first'), n_train=('n_train', 'first'),
                                        n_test=('n_test', 'first'), pos_test=('pos_test', 'first'),
                                        unseen=('test_rows_unseen_device', 'mean'),
                                        oneclass=('test_rows_oneclass_device', 'mean')).reset_index()
    hours = (g['end'] - g['start']).dt.total_seconds() / 3600
    g['Duration'] = ['' if pd.isna(h) else ('<1 h' if h < 1 else (f'{h:.0f} h' if h < 72 else f'{h / 24:.0f} d')) for h in hours]
    out = pd.DataFrame({'Dataset': g['view'].map(VIEWS), 'Cut': (g['cut'] * 100).round().astype(int).astype(str) + '%',
                        'Test start': g['start'].dt.strftime('%Y-%m-%d %H:%M'), 'Test end': g['end'].dt.strftime('%Y-%m-%d %H:%M'),
                        'Duration': g['Duration'], 'Train rows': g['n_train'].map('{:,}'.format),
                        'Test rows': g['n_test'].map('{:,}'.format), 'Attack share': g['pos_test'].round(2),
                        'Unseen-device rows': (g['unseen'] * 100).round(1).astype(str) + '%',
                        'One-class-device rows': (g['oneclass'] * 100).round(1).astype(str) + '%'})
    out.to_csv(P['OUT'] / 'tab2_windows.csv', index=False)
    _tex(out, P['OUT'] / 'tab2_windows.tex', 'Forward-chaining test windows (quantiles of rows, hence unequal durations).',
         'tab:windows')
    return out

METHODS = [  # (tên hiển thị, job trên natural, job đối ứng trên dir0.5 hoặc None)
    ('FedAvg (baseline)', 'natural', 'dir0.5'),
    ('FedProx μ=0.01', 'natural_prox0.01', 'dir0.5_prox0.01'),
    ('FedProx μ=0.1', 'natural_prox0.1', 'dir0.5_prox0.1'),
    ('FedProx μ=1', 'natural_prox1', 'dir0.5_prox1'),
    ('Larger MLP (256-128-64)', 'natural_L', 'dir0.5_L'),
    ('MLP + BatchNorm (FedAvg)', 'natural_bnavg', 'dir0.5_bnavg'),
    ('Local fine-tuning', 'natural_ft', None),
    ('Local fine-tuning, skip one-class', 'natural_ft2', None),
    ('FedBN', 'natural_fedbn', None),
    ('FedBN, skip one-class', 'natural_fedbn2', None),
]

def _fmt(r, d=3):
    return '' if np.isnan(r['mean']) else f"{r['mean']:+.{d}f} [{r['lo']:.{d}f}, {r['hi']:.{d}f}]"

def tab3(cut=0.7):
    rows = []
    for v, name in VIEWS.items():
        gap0 = paired(v, 'dir0.5', 'natural', 'auc', cut=cut)
        for lab, nat, dirj in METHODS:
            auc = level(v, nat, 'auc', cut=cut)
            gain = paired(v, nat, 'natural', 'auc', cut=cut) if nat != 'natural' else dict(mean=0.0, lo=np.nan, hi=np.nan)
            gapm = paired(v, dirj, nat, 'auc', cut=cut) if dirj else dict(mean=np.nan, lo=np.nan, hi=np.nan)
            rows.append({'Dataset': name, 'Method': lab, 'AUC (device)': '' if np.isnan(auc['mean']) else f"{auc['mean']:.3f}",
                         'ΔAUC vs FedAvg (device)': '' if nat == 'natural' else _fmt(gain),
                         'Gap closed': '' if nat == 'natural' or not (gap0['mean'] and np.isfinite(gap0['mean']) and np.isfinite(gain['mean'])) else f"{gain['mean'] / gap0['mean']:.0%}",
                         'Gap Dirichlet − device (same method)': _fmt(gapm) if dirj else 'n/a (needs device clients)'})
    out = pd.DataFrame(rows)
    out.to_csv(P['OUT'] / 'tab3_methods.csv', index=False)
    _tex(out, P['OUT'] / 'tab3_methods.tex', f'Anti-heterogeneity methods at the {int(cut * 100)}\\% cut. Paired 95\\% CIs over seeds.',
         'tab:methods', colfmt='llrrrl')
    return out

def numbers():
    """Các con số trích dẫn trong văn bản (gộp cửa sổ)."""
    spec = [('dir0.5', 'natural', 'auc'), ('iid', 'natural', 'auc'), ('dir0.1', 'natural', 'auc'),
            ('dir0.5', 'natural', 'fpr_at_tpr95'), ('dir0.5_bnavg', 'natural_bnavg', 'auc'),
            ('dir0.5_bnavg', 'natural_bnavg', 'bal_acc_tuned'), ('dir0.1', 'natural', 'fpr_client_p90'),
            ('dir0.5', 'natural', 'fpr_client_p90'), ('central', 'natural', 'fpr_client_p90'),
            ('central', 'dir0.5', 'fpr_client_p90'), ('central_bn', 'natural_bnavg', 'fpr_client_p90'),
            ('natural_bnavg', 'natural', 'auc'), ('dir0.5_bnavg', 'dir0.5', 'auc')]
    rows = []
    for v in VIEWS:
        for a, b, m in spec:
            r = paired(v, a, b, m)
            rows.append({'view': v, 'contrast': f'{a} − {b}', 'metric': m, 'cuts': r['cuts'], 'n_seeds': r['n'],
                         'mean': round(r['mean'], 4), 'ci_low': round(r['lo'], 4), 'ci_high': round(r['hi'], 4)})
    out = pd.DataFrame(rows)
    out.to_csv(P['OUT'] / 'numbers_for_text.csv', index=False)
    return out

def run_counts():
    r = P['R']
    c = r.groupby(['view', 'block']).size().unstack(fill_value=0)
    c['total'] = c.sum(axis=1)
    c.loc['ALL'] = c.sum()
    c.to_csv(P['OUT'] / 'run_counts.csv')
    return c

def make_all():
    fig2(); fig3(); fig4()
    t1, t2, t3 = tab1(), tab2(), tab3()
    n, c = numbers(), run_counts()
    print('Tổng số lần huấn luyện:', int(c.loc['ALL', 'total']))
    print('Đã ghi:', sorted(p.name for p in P['OUT'].iterdir()))
    return t1, t2, t3, n, c

# ---------------------------------------------------------------- bản bảng gọn cho khổ LNCS (12,2 cm), đọc lại từ các CSV ở trên
def _short(ci):
    """'+0.092 [0.076, 0.108]' → '+.092 [.076, .108]'."""
    if not isinstance(ci, str) or '[' not in ci:
        return ci if isinstance(ci, str) else ''
    import re
    return re.sub(r'(?<![\d.])(-?)0\.', r'\1.', ci)

def lncs_tables(out=None):
    out = pathlib.Path(out or P['OUT'])
    t2 = pd.read_csv(out / 'tab2_windows.csv')
    t2['Window'] = t2['Test start'].str[5:10] + ' → ' + t2['Test end'].str[5:10]
    g2 = t2[['Dataset', 'Cut', 'Window', 'Duration', 'Attack share', 'Unseen-device rows', 'One-class-device rows']]
    g2.columns = ['Dataset', 'Cut', 'Test window (MM-DD)', 'Length', 'Attack share', 'Unseen dev.', 'One-class dev.']
    g2 = g2.assign(Dataset=g2['Dataset'].where(g2['Dataset'] != g2['Dataset'].shift(), ''))
    _tex(g2, out / 'tab2_windows_lncs.tex', 'Forward-chaining test windows (row quantiles, hence unequal lengths; the 70\\% and 80\\% windows overlap). '
         'Last two columns: share of test rows from devices unseen in training, and from devices that were single-class in training.',
         'tab:windows', colfmt='llcrrrr')
    t3 = pd.read_csv(out / 'tab3_methods.csv')
    short = {'FedAvg (baseline)': 'FedAvg', 'Larger MLP (256-128-64)': 'MLP-L (256-128-64)',
             'MLP + BatchNorm (FedAvg)': 'MLP-BN (FedAvg)', 'Local fine-tuning': 'Local FT',
             'Local fine-tuning, skip one-class': 'Local FT, skip 1-class', 'FedBN, skip one-class': 'FedBN, skip 1-class'}
    rows = []
    for m in t3['Method'].unique():
        r = {'Method': short.get(m, m)}
        for ds, tag in [('IoT-DIAD (flow)', 'D'), ('ToN-IoT', 'T')]:
            x = t3[(t3['Dataset'] == ds) & (t3['Method'] == m)].iloc[0]
            r[f'{tag}1'] = _short(x['ΔAUC vs FedAvg (device)']) if isinstance(x['ΔAUC vs FedAvg (device)'], str) else f"AUC {x['AUC (device)']:.3f}"
            g = x['Gap Dirichlet − device (same method)']
            r[f'{tag}2'] = '--' if isinstance(g, str) and g.startswith('n/a') else _short(g)
        rows.append(r)
    g3 = pd.DataFrame(rows)
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Methods at the 70\% cut (paired 95\% CIs over five seeds). $\Delta$: device-client AUC gain over device-client FedAvg '
             r"(first row: FedAvg AUC). Gap: Dirichlet ($\alpha{=}0.5$) minus device AUC when both use the method; ``--'' = only defined for device clients.}",
             r'\label{tab:methods}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lllll}', r'\toprule',
             r' & \multicolumn{2}{c}{IoT-DIAD (flow)} & \multicolumn{2}{c}{ToN-IoT} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}',
             r'Method & $\Delta$ vs FedAvg & Gap Dir.\ $-$ device & $\Delta$ vs FedAvg & Gap Dir.\ $-$ device \\', r'\midrule']
    for i, r in g3.iterrows():
        cells = [str(r['Method']).replace('μ', r'$\mu$'), r['D1'], r['D2'], r['T1'], r['T2']]
        lines.append(' & '.join(c.replace('−', '$-$') for c in cells) + r' \\')
        if r['Method'] in ('FedAvg', 'MLP-BN (FedAvg)'):
            lines.append(r'\addlinespace')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (out / 'tab3_methods_lncs.tex').write_text('\n'.join(lines))
    return g2, g3
