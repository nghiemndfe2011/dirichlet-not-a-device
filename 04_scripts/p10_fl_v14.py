"""
P10 — p10_fl_v14.py  (notebook 06c_P10_fl_v14) · fl-v1.4 (20/11/2026)

Câu hỏi (góp ý của T.T. Minh, 19/11/2026): có giá trị α nào để Dir(α) cho kết quả gần với client thiết bị thật không?
Dùng lại toàn bộ vòng chạy của p10_fl_v13b.py (fl-v1.3b); KHÔNG sửa p04_fl.py, p04b_fl_v12.py, p10_fl_v13b.py.

Hai khối (MLP 64-32, FedAvg, 3 mốc cắt q ∈ {0,6; 0,7; 0,8}, 5 seed, cùng tiền xử lý, validation và ngưỡng như fl-v1.3):
  A. Quét α: dir0.05, dir0.2, dir0.3, dir1, dir5. Cùng với dir0.1 và dir0.5 đã có từ khối T → 7 giá trị α.
     → Với mỗi chỉ số, α* (Δ so với natural = 0) nằm ở đâu? Có ổn định giữa chỉ số, bộ dữ liệu và mốc cắt không?
  X. α hiệu chỉnh (matched α), chọn KHÔNG cần huấn luyện, chỉ từ thống kê phân hoạch trên đúng các dòng train:
       oc : α làm số client chỉ có một lớp khớp với natural
       sd : α làm độ lệch chuẩn tỷ lệ tấn công giữa các client khớp với natural
     α được chọn riêng cho mỗi (view, mốc cắt) trên lưới log 0,02–10 (≈ 40 điểm), trung bình qua 5 seed.
     → Khi Dirichlet đã có CÙNG mức lệch nhãn với thiết bị, khoảng chênh so với natural còn không?
       Còn → phần khác biệt nằm ở đặc trưng/thời gian của thiết bị, không phải ở lệch nhãn.

Kết quả huấn luyện ghi CHUNG vào 05_results/p10/fl-v1.3/results.csv (để ghép cặp theo seed với natural, dir0.1, dir0.5
đã có; run_id cũ không đổi nên các lần đã xong được bỏ qua). Tổng hợp riêng của fl-v1.4 ghi vào 05_results/p10/fl-v1.4/:
  alpha_match.csv     thống kê phân hoạch theo α (và natural), theo view × mốc cắt × seed
  alpha_matched.csv   α hiệu chỉnh đã chọn cho mỗi view × mốc cắt
  alpha_curve.csv     Δ(dirα − natural) theo α, có CI 95% theo seed; gộp 3 mốc và từng mốc
  alpha_star.csv      α* nội suy (log α) nơi đường Δ trung bình cắt 0; kèm khoảng α* theo từng seed
  matched_ci.csv      Δ(dir α hiệu chỉnh − natural), gộp 3 mốc và từng mốc
  figA_alpha_sweep.pdf  hình nháp (chưa phải hình của bài)
Ước tính: 150 lần chạy khối A + tối đa 60 lần khối X; khoảng 1,5–2 giờ trên T4.
"""
import pathlib
import numpy as np
import pandas as pd
import p04_fl as F
import p10_fl_v13b as V

CODE_VERSION = 'fl-v1.4'
SWEEP_NEW = [0.05, 0.2, 0.3, 1.0, 5.0]
SWEEP_ALL = sorted(SWEEP_NEW + [0.1, 0.5])
GRID = sorted({float(f'{x:.3g}') for x in np.geomspace(0.02, 10, 41)})
TARGETS = {'oc': 'oc_share', 'sd': 'posrate_sd'}
METRICS = ['auc', 'fpr_at_tpr95', 'fpr_client_p90', 'bal_acc_tuned']
P = {}

def job(a):
    return f'dir{a:g}'

def init(base):
    V.init(base)                                    # results.csv dùng chung: 05_results/p10/fl-v1.3/
    out = pathlib.Path(f'{base}/05_results/p10/{CODE_VERSION}')
    out.mkdir(parents=True, exist_ok=True)
    P.update({'OUT': out, 'RES': V.P['RES']})
    return P

say = lambda m: F.say(m)

# ---------------------------------------------------------------- thống kê phân hoạch (không huấn luyện)
def _split(info, q, seed):
    """Tái tạo đúng các dòng train như V.run_all (mốc cắt, rồi tách 10% validation phân tầng)."""
    from sklearn.model_selection import train_test_split
    tr, te, _ = V.time_fold(info, q)
    if len(tr) < 100 or len(te) < 100 or len(np.unique(info['y'][tr])) < 2:
        return None
    try:
        tr, _ = train_test_split(tr, test_size=F.VAL_SHARE, random_state=seed, stratify=info['y'][tr])
    except ValueError:
        tr, _ = train_test_split(tr, test_size=F.VAL_SHARE, random_state=seed)
    return tr

def _stats(parts, y):
    parts = [p for p in parts if len(p)]
    sz = np.array([len(p) for p in parts], dtype=float); pr = np.array([y[p].mean() for p in parts])
    oc = int(((pr == 0) | (pr == 1)).sum())
    return {'n_clients': len(parts), 'one_class': oc, 'oc_share': oc / len(parts),
            'posrate_sd': float(pr.std()), 'size_cv': float(sz.std() / sz.mean())}

def match_alpha(views=None, grid=None):
    """Bước 1: thống kê phân hoạch theo α, chọn α hiệu chỉnh. Ghi alpha_match.csv và alpha_matched.csv."""
    grid = grid or GRID
    rows = []
    for v in (views or V.VIEWS):
        X, info = V.load_view(v)
        for q in V.CUTS:
            for seed in V.SEEDS:
                tr = _split(info, q, seed)
                if tr is None:
                    continue
                nat = F.natural_parts(tr, info); k = len(nat)
                rows.append({'view': v, 'cut': q, 'seed': seed, 'partition': 'natural', 'alpha': np.nan,
                             **_stats(nat, info['y'])})
                for a in sorted(set(grid) | set(SWEEP_ALL)):
                    parts = F.partition(tr, info, job(a), seed, n_clients=k)[0]
                    rows.append({'view': v, 'cut': q, 'seed': seed, 'partition': job(a), 'alpha': a,
                                 **_stats(parts, info['y'])})
        say(f'{v}: đã tính thống kê phân hoạch cho {len(grid)} giá trị α')
    st = pd.DataFrame(rows)
    st.to_csv(P['OUT'] / 'alpha_match.csv', index=False)
    m = st.groupby(['view', 'cut', 'partition', 'alpha'], dropna=False)[['oc_share', 'posrate_sd', 'size_cv']].mean()
    m = m.reset_index()
    sel = []
    for (v, q), s in m.groupby(['view', 'cut']):
        nat = s[s.partition == 'natural'].iloc[0]
        d = s[s.partition != 'natural']
        d = d[d.alpha.isin(grid)]
        for tag, col in TARGETS.items():
            i = (d[col] - nat[col]).abs().idxmin()
            sel.append({'view': v, 'cut': q, 'target': tag, 'alpha': d.loc[i, 'alpha'], 'job': job(d.loc[i, 'alpha']),
                        'stat': col, 'natural_value': round(nat[col], 4), 'dir_value': round(d.loc[i, col], 4),
                        'natural_size_cv': round(nat['size_cv'], 3), 'dir_size_cv': round(d.loc[i, 'size_cv'], 3)})
    sel = pd.DataFrame(sel)
    sel.to_csv(P['OUT'] / 'alpha_matched.csv', index=False)
    return st, sel

# ---------------------------------------------------------------- huấn luyện (dùng lại V.run_all)
def _plan_for(v, blocks, matched):
    out, seen = [], set()
    if 'A' in blocks:
        for q in V.CUTS:
            for a in SWEEP_NEW:
                out.append(('A', q, job(a)))
    if 'X' in blocks:
        for _, r in matched[matched.view == v].iterrows():
            out.append(('X', r['cut'], r['job']))
    res = []
    for b, q, j in out:                     # bỏ trùng (α hiệu chỉnh có thể trùng một giá trị quét)
        if (q, j) not in seen:
            seen.add((q, j)); res.append((b, q, j))
    return res

def run_all(blocks=('A', 'X'), views=None):
    mp = P['OUT'] / 'alpha_matched.csv'
    if 'X' in blocks and not mp.exists():
        raise RuntimeError('Chưa có alpha_matched.csv: chạy match_alpha() trước')
    matched = pd.read_csv(mp) if mp.exists() else pd.DataFrame(columns=['view', 'cut', 'job'])
    old = V._plan
    try:
        for v in (views or V.VIEWS):
            plan = _plan_for(v, blocks, matched)
            say(f'===== {CODE_VERSION} {v}: {len(plan)} cấu hình × {len(V.SEEDS)} seed =====')
            V._plan = lambda _b, plan=plan: plan
            V.run_all(blocks=tuple(blocks), views=[v])
    finally:
        V._plan = old

# ---------------------------------------------------------------- tổng hợp
def _dir_alpha(p):
    if not isinstance(p, str) or not p.startswith('dir') or '_' in p:
        return None
    try:
        return float(p[3:])
    except ValueError:
        return None

def _crossings(alphas, deltas):
    """Các điểm Δ đổi dấu, nội suy tuyến tính theo log α."""
    a, d = np.log10(np.asarray(alphas, float)), np.asarray(deltas, float)
    out = []
    for i in range(len(a) - 1):
        if np.isnan(d[i]) or np.isnan(d[i + 1]):
            continue
        if d[i] == 0:
            out.append(10 ** a[i])
        elif d[i] * d[i + 1] < 0:
            out.append(10 ** (a[i] + (a[i + 1] - a[i]) * (-d[i]) / (d[i + 1] - d[i])))
    if len(d) and d[-1] == 0:
        out.append(10 ** a[-1])
    return out

def _deltas(s, a_job, metric):
    """Δ theo (seed, cut) giữa một job dir và natural."""
    w = s.pivot_table(index=['seed', 'cut'], columns='partition', values=metric)
    if a_job not in w or 'natural' not in w:
        return None
    return (w[a_job] - w['natural']).dropna()

def summary():
    r = pd.read_csv(P['RES'])
    r = r[~r['note'].fillna('').str.contains('LỖI')]
    r = r.drop_duplicates('run_id', keep='last')
    r['alpha'] = r['partition'].map(_dir_alpha)
    r = r[(r.partition == 'natural') | r.alpha.notna()]
    curve, star, match = [], [], []
    matched = pd.read_csv(P['OUT'] / 'alpha_matched.csv') if (P['OUT'] / 'alpha_matched.csv').exists() else None
    for v, s in r.groupby('view'):
        alphas = [a for a in SWEEP_ALL if job(a) in set(s.partition)]
        for m in METRICS:
            if m not in s:
                continue
            per = {}
            for a in alphas:
                dd = _deltas(s, job(a), m)
                if dd is None or dd.empty:
                    continue
                per[a] = dd
                cuts = sorted(dd.index.get_level_values('cut').unique())
                c = V._ci(dd.groupby(level='seed').mean()) if len(cuts) >= 2 else None
                if c:
                    curve.append({'view': v, 'cut': 'pooled', 'alpha': a, 'metric': m, 'n_seeds': c[0],
                                  'mean_delta': round(c[1], 4), 'ci95_low': round(c[2], 4), 'ci95_high': round(c[3], 4)})
                for q in cuts:
                    c = V._ci(dd.xs(q, level='cut'))
                    if c:
                        curve.append({'view': v, 'cut': q, 'alpha': a, 'metric': m, 'n_seeds': c[0],
                                      'mean_delta': round(c[1], 4), 'ci95_low': round(c[2], 4),
                                      'ci95_high': round(c[3], 4)})
            if len(per) < 2:
                continue
            al = sorted(per)
            # α* trên đường trung bình (gộp và từng mốc) + khoảng α* theo từng seed (đường gộp của seed đó)
            df = pd.DataFrame({a: per[a] for a in al})
            levels = [('pooled', df.groupby(level='seed').mean())] + \
                     [(q, df.xs(q, level='cut')) for q in sorted(df.index.get_level_values('cut').unique())]
            for lab, tab in levels:
                mean_cross = _crossings(al, tab.mean().values)
                seed_cross = [x for _, row in tab.iterrows() for x in _crossings(al, row.values)[:1]]
                star.append({'view': v, 'cut': lab, 'metric': m,
                             'alpha_star': '; '.join(f'{x:.3g}' for x in mean_cross) or 'none',
                             'sign_if_none': ('' if mean_cross else ('dir > natural at all α' if (tab.mean() > 0).all()
                                              else 'dir < natural at all α' if (tab.mean() < 0).all() else 'mixed')),
                             'n_seeds_with_crossing': len(seed_cross), 'n_seeds': len(tab),
                             'seed_alpha_star_min': round(min(seed_cross), 3) if seed_cross else None,
                             'seed_alpha_star_max': round(max(seed_cross), 3) if seed_cross else None})
        if matched is not None:
            for tag, mm in matched[matched.view == v].groupby('target'):
                for m in METRICS:
                    parts = []
                    for _, rr in mm.iterrows():
                        dd = _deltas(s, rr['job'], m)
                        if dd is not None and not dd.empty and rr['cut'] in dd.index.get_level_values('cut'):
                            parts.append(dd.xs(rr['cut'], level='cut', drop_level=False))
                    if not parts:
                        continue
                    dd = pd.concat(parts)
                    al = ', '.join(f'q{r2.cut:g}: {r2.alpha:g}' for _, r2 in mm.iterrows())
                    c = V._ci(dd.groupby(level='seed').mean()) if dd.index.get_level_values('cut').nunique() >= 2 else None
                    if c:
                        match.append({'view': v, 'target': tag, 'alphas': al, 'cut': 'pooled', 'metric': m,
                                      'n_seeds': c[0], 'mean_delta': round(c[1], 4), 'ci95_low': round(c[2], 4),
                                      'ci95_high': round(c[3], 4), 'n_positive': c[4]})
                    for q in sorted(dd.index.get_level_values('cut').unique()):
                        c = V._ci(dd.xs(q, level='cut'))
                        if c:
                            match.append({'view': v, 'target': tag, 'alphas': al, 'cut': q, 'metric': m,
                                          'n_seeds': c[0], 'mean_delta': round(c[1], 4), 'ci95_low': round(c[2], 4),
                                          'ci95_high': round(c[3], 4), 'n_positive': c[4]})
    c1, c2, c3 = pd.DataFrame(curve), pd.DataFrame(star), pd.DataFrame(match)
    c1.to_csv(P['OUT'] / 'alpha_curve.csv', index=False)
    c2.to_csv(P['OUT'] / 'alpha_star.csv', index=False)
    c3.to_csv(P['OUT'] / 'matched_ci.csv', index=False)
    return c1, c2, c3

def figure(metrics=('auc', 'fpr_client_p90')):
    """Hình nháp: Δ(dirα − natural) gộp 3 mốc theo log α, có dải CI 95%; dấu × = α hiệu chỉnh."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = pd.read_csv(P['OUT'] / 'alpha_curve.csv'); c = c[c.cut == 'pooled']
    mt = pd.read_csv(P['OUT'] / 'matched_ci.csv') if (P['OUT'] / 'matched_ci.csv').exists() else None
    views = sorted(c.view.unique())
    fig, ax = plt.subplots(len(metrics), len(views), figsize=(3.4 * len(views), 2.4 * len(metrics)), squeeze=False)
    for j, v in enumerate(views):
        for i, m in enumerate(metrics):
            s = c[(c.view == v) & (c.metric == m)].sort_values('alpha'); a = ax[i][j]
            a.fill_between(s.alpha, s.ci95_low, s.ci95_high, alpha=.25, color='0.4')
            a.plot(s.alpha, s.mean_delta, 'o-', color='0.1', ms=3)
            a.axhline(0, color='0.5', lw=.8, ls='--'); a.set_xscale('log')
            if mt is not None and not mt.empty:
                k = mt[(mt.view == v) & (mt.metric == m) & (mt.cut == 'pooled')]
                for _, rr in k.iterrows():      # vẽ tại trung bình nhân của các α hiệu chỉnh (mỗi mốc một α)
                    xs = [float(t.split(':')[1]) for t in str(rr.alphas).split(',')]
                    a.errorbar([float(np.exp(np.mean(np.log(xs))))], [rr.mean_delta],
                               yerr=[[rr.mean_delta - rr.ci95_low], [rr.ci95_high - rr.mean_delta]],
                               fmt='x', color='C3' if rr.target == 'oc' else 'C0', label=f'matched ({rr.target})', capsize=2)
            a.set_title(f'{v} — Δ{m}', fontsize=8); a.tick_params(labelsize=7)
            if i == len(metrics) - 1:
                a.set_xlabel('Dirichlet α (log)', fontsize=8)
    h, l = ax[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, fontsize=7, loc='lower center', ncol=2)
    fig.tight_layout(rect=(0, .05, 1, 1))
    f = P['OUT'] / 'figA_alpha_sweep.pdf'; fig.savefig(f); plt.close(fig)
    return f
