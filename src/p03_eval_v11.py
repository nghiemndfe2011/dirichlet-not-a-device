"""
HMSRE_PERFID4IoT — p03_eval_v11.py  (notebook 03b: giao thức đánh giá eval-v1.1, khắc phục điểm yếu của eval-v1.0)

Thay đổi so với eval-v1.0 (xem claude/34-P02-eval-v1.0-results.md §3):
  1. Chia theo nhóm/dòng bằng K-fold (5 fold): mỗi nhóm được test đúng một lần → phương sai thấp, phủ hết nhóm.
     row → StratifiedKFold; session/client → StratifiedGroupKFold; time → 3 điểm cắt (60/70/80%).
  2. Thêm chỉ số không phụ thuộc ngưỡng: PR-AUC (lớp tấn công và lớp bình thường), FPR tại TPR = 0,95.
  3. NF-v3: 'session' đổi thành 'xdataset' (train ToN → test BoT và ngược lại).
  4. Kiểu chia mới 'family' (IoT-DIAD nhãn B): giữ hẳn một họ tấn công (DDoS / DoS / Mirai) và một phiên benign để test.
  5. Thêm mô hình MLP (cần cho học liên kết) ở các điều kiện chính.
  6. Sàng lọc lối tắt: AUC của từng đặc trưng đơn lẻ (shortcut_screen.csv).
  v1.1.1 (05/11/2026): giá trị inf (đặc trưng tốc độ của CICFlowMeter) được đổi thành NaN trước khi sàng lọc và huấn luyện.
"""
import os, json, time, hashlib, pathlib, datetime, itertools
import numpy as np
import pandas as pd
import polars as pl

EVAL_VERSION = 'eval-v1.1'
DATA_VERSION = 'data-v1.1'
SAMPLE_CAP = 400_000
N_FOLDS = 5
TIME_CUTS = [0.6, 0.7, 0.8]
FAMILIES = ['DDoS', 'DoS', 'Mirai']
MLP_CONDITIONS = 'main'      # 'main' = MLP chỉ chạy ở điều kiện dễ dãi và điều kiện ports=0, dedup=1; 'none' = bỏ MLP

VIEWS = {
    'iotdiad_packet_A': dict(ds='iotdiad_packet', y='y_A', splits=['row', 'session', 'client'],
                             ports=['k_src_port', 'k_dst_port'], drop_unassigned=True),
    'iotdiad_packet_B': dict(ds='iotdiad_packet', y='y_B', splits=['row', 'session', 'client', 'family'],
                             ports=['k_src_port', 'k_dst_port'], drop_unassigned=True),
    'iotdiad_flow_A':   dict(ds='iotdiad_flow', y='y_A', splits=['row', 'session', 'client', 'time'],
                             ports=['k_src_port', 'k_dst_port'], time='k_time', drop_unassigned=True),
    'iotdiad_flow_B':   dict(ds='iotdiad_flow', y='y_B', filt='k_b_reliable',
                             splits=['row', 'session', 'client', 'time', 'family'],
                             ports=['k_src_port', 'k_dst_port'], time='k_time', drop_unassigned=True),
    'ton_iot':          dict(ds='ton_iot/processed', y='y', splits=['row', 'client', 'time'],
                             ports=['k_src_port', 'k_dst_port'], time='k_time_epoch'),
    'edge':             dict(ds='edge', y='y', splits=['row'], ports=[]),
    'nf_v3':            dict(ds='nf_v3', y='y', splits=['row', 'xdataset'], ports=['k_l4_src_port', 'k_l4_dst_port']),
    'nbaiot':           dict(ds='nbaiot', y='y', splits=['row', 'client'], ports=[]),
}
STRICT_ORDER = ['client', 'session', 'family', 'time', 'xdataset']

P = {}

def init(base):
    P['BASE'] = base
    P['DER'] = pathlib.Path(f'{base}/02_data/derived/{DATA_VERSION}')
    P['OUT'] = pathlib.Path(f'{base}/05_results/p03/{EVAL_VERSION}')
    P['SMP'] = P['OUT'] / 'samples'
    P['SMP'].mkdir(parents=True, exist_ok=True)
    P['RES'] = P['OUT'] / 'results.csv'
    P['LOG'] = P['OUT'] / 'run_log.txt'
    assert (P['DER'] / '_meta' / 'VERSION.json').exists(), f'Chưa có {DATA_VERSION} đã đóng băng'
    return P

def say(msg):
    line = f'{datetime.datetime.now().strftime("%H:%M:%S")}  {msg}'
    print(line, flush=True)
    with open(P['LOG'], 'a') as fh:
        fh.write(line + '\n')

# ---------------------------------------------------------------- 1. mẫu cố định (như eval-v1.0, thêm k_category)
def build_sample(view, force=False):
    cfg = VIEWS[view]
    out = P['SMP'] / f'{view}.parquet'
    if out.exists() and not force:
        return pl.read_parquet(out)
    files = sorted((P['DER'] / cfg['ds']).rglob('*.parquet'))
    schemas = [pl.scan_parquet(f).collect_schema() for f in files]
    common = set(schemas[0].names()).intersection(*[set(s.names()) for s in schemas[1:]])
    names = [c for c in schemas[0].names() if c in common]
    feats = [c for c in names if not c.startswith(('k_', 'y_')) and c not in ('y', 'y_attack')]
    keys = [c for c in ['k_session', 'k_client', 'k_category', cfg.get('time')] + cfg['ports'] if c and c in names]
    ycol = cfg['y']
    lfs = []
    for f in files:
        lf = pl.scan_parquet(f).filter(pl.col(ycol).is_not_null())
        if cfg.get('filt'):
            lf = lf.filter(pl.col(cfg['filt']))
        if cfg.get('drop_unassigned'):
            lf = lf.filter(pl.col('k_client') != 'unassigned')
        n = lf.select(pl.len()).collect().item()
        if n:
            lfs.append((lf, n))
    per = max(1, SAMPLE_CAP // max(1, len(lfs)))
    parts = [lf.select(feats + keys + [ycol]).gather_every(max(1, n // per)).head(per).collect() for lf, n in lfs]
    d = pl.concat(parts, how='diagonal_relaxed').rename({ycol: 'y'})
    if 'k_time' in d.columns:
        d = d.with_columns(pl.col('k_time').dt.epoch('s').cast(pl.Float64).alias('t'))
    elif cfg.get('time') in d.columns:
        d = d.with_columns(pl.col(cfg['time']).cast(pl.Float64).alias('t'))
    for c in cfg['ports']:
        if c in d.columns:
            d = d.with_columns(pl.col(c).cast(pl.Float64, strict=False))
    cats = [c for c in feats if d.schema[c] in (pl.Utf8, pl.String, pl.Categorical, pl.Boolean)]
    d = d.with_columns([pl.col(c).cast(pl.Utf8).cast(pl.Categorical).to_physical().cast(pl.Float64) for c in cats])
    d = d.with_columns(pl.col('y').cast(pl.Int8))
    d.write_parquet(out)
    meta = {'view': view, 'rows': d.height, 'files_used': len(lfs), 'per_file': per, 'features': feats,
            'ports': [c for c in cfg['ports'] if c in d.columns], 'pos_rate': float(d['y'].mean()),
            'sha1': hashlib.sha1(d.hash_rows(seed=0).to_numpy().tobytes()).hexdigest()[:16]}
    json.dump(meta, open(P['SMP'] / f'{view}.json', 'w'), indent=1, ensure_ascii=False)
    say(f'Mẫu {view}: {d.height:,} dòng, {len(feats)} đặc trưng, tỷ lệ dương {meta["pos_rate"]:.3f}')
    return d

# ---------------------------------------------------------------- 2. các fold
def folds(d, split, seed=0):
    """Trả về danh sách (fold_id, train_idx, test_idx, note)."""
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    y = d['y'].to_numpy().astype(int)
    idx = np.arange(d.height)
    out = []
    if split == 'row':
        for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(idx, y)):
            out.append((k, tr, te, ''))
    elif split in ('session', 'client'):
        g = d['k_session' if split == 'session' else 'k_client'].cast(pl.Utf8).to_numpy()
        ng = len(np.unique(g))
        if ng < 2:
            return [(0, idx, idx[:0], f'groups={ng} (<2, không chia được)')]
        kf = StratifiedGroupKFold(min(N_FOLDS, ng), shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(kf.split(idx, y, g)):
            out.append((k, tr, te, f'groups={ng}, test_groups={len(np.unique(g[te]))}'))
    elif split == 'time':
        t = d['t'].to_numpy()
        ok = idx[~np.isnan(t)]
        for k, q in enumerate(TIME_CUTS):
            cut = np.quantile(t[ok], q)
            out.append((k, ok[t[ok] <= cut], ok[t[ok] > cut], f'cut_q={q}, cut={pd.to_datetime(cut, unit="s")}'))
    elif split == 'family':
        cat = d['k_category'].cast(pl.Utf8).to_numpy()
        ses = d['k_session'].cast(pl.Utf8).to_numpy()
        ben = sorted(np.unique(ses[cat == 'Benign']))
        for k, fam in enumerate(FAMILIES):
            if not (cat == fam).any():
                continue
            hold_b = ben[k % len(ben)] if ben else None
            te = idx[(cat == fam) | ((cat == 'Benign') & (ses == hold_b))]
            tr = idx[(cat != fam) & ~((cat == 'Benign') & (ses == hold_b))]
            out.append((k, tr, te, f'held_family={fam}, held_benign={hold_b}'))
    elif split == 'xdataset':
        ses = d['k_session'].cast(pl.Utf8).to_numpy()
        for k, src in enumerate(sorted(np.unique(ses))):
            out.append((k, idx[ses == src], idx[ses != src], f'train={src}'))
    else:
        raise ValueError(split)
    return out

# ---------------------------------------------------------------- 3. một lần chạy
def metrics(y, p):
    from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score,
                                 recall_score, confusion_matrix, roc_curve)
    yh = (p >= 0.5).astype(int)
    r = {'f1_macro': f1_score(y, yh, average='macro'), 'bal_acc': balanced_accuracy_score(y, yh),
         'recall': recall_score(y, yh, zero_division=0)}
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    r['fpr'] = fp / (fp + tn) if (fp + tn) else np.nan
    if len(np.unique(y)) == 2:
        r['auc'] = roc_auc_score(y, p)
        r['pr_auc_attack'] = average_precision_score(y, p)
        r['pr_auc_benign'] = average_precision_score(1 - y, 1 - p)
        fpr, tpr, _ = roc_curve(y, p)
        r['fpr_at_tpr95'] = float(fpr[np.argmax(tpr >= 0.95)])
    return {k: round(float(v), 4) for k, v in r.items()}

def make_model(name, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if name == 'hgb':
        return HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.neural_network import MLPClassifier
    return make_pipeline(SimpleImputer(strategy='median'),
                         QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=100_000, random_state=seed),
                         MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=1024, max_iter=30, early_stopping=True,
                                       n_iter_no_change=4, random_state=seed))

def run_fold(X, y, tr, te, model, seed):
    r = {'n_train': len(tr), 'n_test': len(te), 'pos_train': round(float(y[tr].mean()), 4) if len(tr) else None,
         'pos_test': round(float(y[te].mean()), 4) if len(te) else None}
    if len(np.unique(y[tr])) < 2 or len(te) == 0:
        r['note2'] = 'train chỉ 1 lớp'; return r
    t0 = time.time()
    clf = make_model(model, seed).fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    r['fit_s'] = round(time.time() - t0, 1)
    r.update(metrics(y[te], p))
    if len(np.unique(y[te])) < 2:
        r['note2'] = 'test chỉ 1 lớp'
    return r

def conditions(view):
    cfg = VIEWS[view]
    for split, ports, dedup in itertools.product(cfg['splits'], [False, True] if cfg['ports'] else [False], [False, True]):
        models = ['hgb']
        lax = split == 'row' and ports == bool(cfg['ports']) and not dedup
        if MLP_CONDITIONS == 'main' and (lax or (not ports and dedup)):
            models.append('mlp')
        for m in models:
            yield split, ports, dedup, m

def run_all(views=None):
    done = set(pd.read_csv(P['RES'])['run_id']) if P['RES'].exists() else set()
    views = views or list(VIEWS)
    say(f'===== {EVAL_VERSION}: {len(views)} view, đã có {len(done)} dòng kết quả =====')
    for v in views:
        d = build_sample(v)
        meta = json.load(open(P['SMP'] / f'{v}.json'))
        for split, ports, dedup, model in conditions(v):
            cond = f'{v}|{split}|ports={int(ports)}|dedup={int(dedup)}|{model}'
            if f'{cond}|f0' in done:          # điều kiện đã chạy (fold 0 có mặt)
                continue
            feats = meta['features'] + (meta['ports'] if ports else [])
            dd = d.unique(subset=feats + ['y'], keep='first', maintain_order=True) if dedup else d
            X = dd.select(feats).to_numpy().astype('float64')
            X[~np.isfinite(X)] = np.nan          # inf và giá trị vượt float32 → NaN (HGB xử lý NaN; MLP điền trung vị)
            X = np.clip(X, -3e38, 3e38).astype('float32')
            y = dd['y'].to_numpy().astype(int)
            rows = []
            try:
                fl = folds(dd, split)
            except Exception as e:
                fl = [(0, np.arange(dd.height), np.arange(0), f'LỖI chia: {e}'[:200])]
            for k, tr, te, note in fl:
                try:
                    r = run_fold(X, y, tr, te, model, seed=k)
                except Exception as e:
                    r = {'note2': f'LỖI: {e}'[:300]}
                rows.append({'run_id': f'{cond}|f{k}', 'view': v, 'split': split, 'ports': ports, 'dedup': dedup,
                             'model': model, 'fold': k, 'n_rows': dd.height, 'dedup_removed': d.height - dd.height,
                             'note': (note + (' | ' + r.pop('note2') if 'note2' in r else '')), **r})
            pd.DataFrame(rows).to_csv(P['RES'], mode='a', index=False, header=not P['RES'].exists())
            s = pd.DataFrame(rows)
            say(f'{cond}: {len(rows)} fold | AUC={s.get("auc", pd.Series(dtype=float)).mean():.4f} '
                f'F1={s.get("f1_macro", pd.Series(dtype=float)).mean():.4f} FPR={s.get("fpr", pd.Series(dtype=float)).mean():.4f}')
    say('===== XONG =====')

# ---------------------------------------------------------------- 4. sàng lọc lối tắt
def shortcut_screen(views=('iotdiad_packet_B', 'iotdiad_flow_B', 'iotdiad_packet_A', 'ton_iot'), n=100_000):
    """AUC của từng đặc trưng đơn lẻ (lấy max(AUC, 1−AUC)); ≥ 0,99 = một đặc trưng gần như tự quyết định nhãn."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for v in views:
        d = build_sample(v)
        meta = json.load(open(P['SMP'] / f'{v}.json'))
        s = d.sample(min(n, d.height), seed=0)
        y = s['y'].to_numpy().astype(int)
        for c in meta['features'] + meta['ports']:
            x = s[c].cast(pl.Float64).to_numpy()
            ok = np.isfinite(x)          # inf (ví dụ Flow Bytes/s khi duration = 0) coi như thiếu
            if ok.sum() < 100 or len(np.unique(y[ok])) < 2 or len(np.unique(x[ok])) < 2:
                continue
            a = roc_auc_score(y[ok], x[ok])
            rows.append({'view': v, 'feature': c, 'auc_single': round(max(a, 1 - a), 4),
                         'coverage': round(ok.mean(), 3), 'n_unique': int(len(np.unique(x[ok]))),
                         'is_port': c in meta['ports']})
    out = pd.DataFrame(rows).sort_values(['view', 'auc_single'], ascending=[True, False])
    out.to_csv(P['OUT'] / 'shortcut_screen.csv', index=False)
    return out

# ---------------------------------------------------------------- 5. tổng hợp
MET = ['auc', 'pr_auc_attack', 'pr_auc_benign', 'f1_macro', 'bal_acc', 'fpr', 'fpr_at_tpr95']

def summary():
    r = pd.read_csv(P['RES'])
    agg = {f'{m}': (m, 'mean') for m in MET if m in r}
    agg.update({f'{m}_sd': (m, 'std') for m in ['auc', 'f1_macro', 'fpr'] if m in r})
    agg['folds'] = ('fold', 'count')
    agg['dedup_removed'] = ('dedup_removed', 'first')
    g = r.groupby(['view', 'model', 'split', 'ports', 'dedup']).agg(**agg).round(4).reset_index()
    g.to_csv(P['OUT'] / 'summary_by_condition.csv', index=False)
    rows = []
    for (v, m), s in g.groupby(['view', 'model']):
        cfg = VIEWS[v]
        lax = s[(s.split == 'row') & (s.ports == bool(cfg['ports'])) & (~s.dedup)]
        if lax.empty:
            continue
        for sp in [x for x in STRICT_ORDER if x in cfg['splits']]:
            st = s[(s.split == sp) & (~s.ports) & (s.dedup)]
            if st.empty:
                continue
            row = {'view': v, 'model': m, 'strict_split': sp}
            for met in ['auc', 'f1_macro', 'bal_acc', 'fpr', 'fpr_at_tpr95', 'pr_auc_benign']:
                if met in s:
                    a, b = lax[met].iloc[0], st[met].iloc[0]
                    row[f'{met}_lax'], row[f'{met}_strict'] = a, b
                    row[f'delta_{met}'] = round(a - b, 4) if pd.notna(a) and pd.notna(b) else None
            row['f1_sd_strict'] = st['f1_macro_sd'].iloc[0] if 'f1_macro_sd' in st else None
            rows.append(row)
    inf = pd.DataFrame(rows)
    inf.to_csv(P['OUT'] / 'inflation_lax_vs_strict.csv', index=False)
    return g, inf
