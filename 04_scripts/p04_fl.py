"""
HMSRE_PERFID4IoT — p04_fl.py  (notebook 04: học liên kết FedAvg dưới các giao thức đánh giá) · fl-v1.1 (05/11/2026)

Câu hỏi: kết luận về FL-IDS thay đổi thế nào khi (a) client được chia theo thiết bị thật thay vì Dirichlet, và
(b) bộ test là thiết bị / họ tấn công / thời gian chưa thấy thay vì chia ngẫu nhiên?

Thiết kế (theo claude/38-P02-eval-v1.1-results.md §3):
  View        : iotdiad_flow_B (reliable), iotdiad_packet_A, ton_iot, nbaiot (đối chứng "trần")
  Cách chia test (vòng ngoài): row (dễ dãi) | client (thiết bị chưa thấy, 3 fold nhóm) | time (30% cuối) | family (flow_B)
  Phân hoạch client (trên phần train): natural (mỗi thiết bị ≥ MIN_CLIENT_ROWS dòng là một client, thiết bị nhỏ gộp thành 'pool') | iid | dir0.1 | dir0.5 | dir1.0 (cùng số client)
  Mô hình     : MLP 64-32 (PyTorch), FedAvg, ROUNDS vòng × LOCAL_EPOCHS; kèm đường cơ sở huấn luyện tập trung (central)
  Đặc trưng   : không cổng, đã loại trùng (cấu hình "nghiêm ngặt" của eval-v1.1)
  Lặp lại     : SEEDS
Đầu vào: mẫu cố định của eval-v1.1 (05_results/p03/eval-v1.1/samples/). Đầu ra: 05_results/p04/fl-v1.1/.
fl-v1.1 (05/11/2026) sửa 4 điểm của fl-v1.0:
  1. natural không bỏ dòng: mọi thiết bị ≥ MIN_CLIENT_ROWS là một client, phần còn lại gộp thành client 'pool';
     iid và Dirichlet dùng CÙNG số client với natural (so sánh công bằng). fl-v1.0 (top-20 thiết bị) bỏ 11–44% dòng train của IoT-DIAD ở natural.
  2. Thêm ngưỡng chọn trên tập validation (10% train): f1_tuned, fpr_tuned, bal_acc_tuned (ngưỡng tối đa balanced accuracy).
     fl-v1.0 với ngưỡng 0,5 bị sập về "đoán toàn tấn công" ở packet_A (FPR ≈ 1) dù AUC 0,95.
  3. SimpleImputer(keep_empty_features=True): sửa lỗi lệch số cột khi một cột toàn NaN trong train (ToN-IoT).
  4. Ghi n_clients thực tế theo từng fold.
Ghi chú phương pháp: bộ chuẩn hoá (điền trung vị + QuantileTransformer) được fit trên toàn bộ phần train (giả định phổ biến
trong FL-IDS; nêu trong threats to validity).
"""
import os, json, time, pathlib, datetime, itertools, traceback
import numpy as np
import pandas as pd
import polars as pl

FL_VERSION = 'fl-v1.1'
EVAL_SAMPLES = 'eval-v1.1'
K_CLIENTS = 20          # chỉ dùng khi không có phân hoạch natural
MIN_CLIENT_ROWS = 500   # natural: thiết bị có < 500 dòng train được gộp vào một client 'pool' (không bỏ dòng nào)
VAL_SHARE = 0.1         # 10% train (phân tầng) để chọn ngưỡng quyết định
ROUNDS = 30
LOCAL_EPOCHS = 1
BATCH = 512
LR = 1e-3
SEEDS = [0, 1]
CLIENT_FOLDS = 3
TEST_SIZE = 0.3
PARTITIONS = ['natural', 'iid', 'dir0.1', 'dir0.5', 'dir1.0']
FAMILIES = ['DDoS', 'DoS', 'Mirai']

VIEWS = {
    'iotdiad_flow_B':   ['row', 'client', 'time', 'family'],
    'iotdiad_packet_A': ['row', 'client'],
    'ton_iot':          ['row', 'client', 'time'],
    'nbaiot':           ['row', 'client'],
}
P = {}
COLS = ['run_id', 'view', 'split', 'partition', 'fold', 'seed', 'n_train', 'n_test', 'pos_test', 'n_clients',
        'dropped_train_rows', 'client_size_cv', 'client_posrate_sd', 'clients_one_class', 'auc', 'f1_macro', 'bal_acc',
        'recall', 'fpr', 'fpr_at_tpr95', 'pr_auc_benign', 'fpr_client_median', 'fpr_client_p90',
        'n_test_clients_benign', 'thr_tuned', 'f1_tuned', 'bal_acc_tuned', 'fpr_tuned', 'fit_s', 'note']

def init(base):
    P['BASE'] = base
    P['SMP'] = pathlib.Path(f'{base}/05_results/p03/{EVAL_SAMPLES}/samples')
    P['OUT'] = pathlib.Path(f'{base}/05_results/p04/{FL_VERSION}')
    P['OUT'].mkdir(parents=True, exist_ok=True)
    P['RES'] = P['OUT'] / 'results.csv'
    P['LOG'] = P['OUT'] / 'run_log.txt'
    for v in VIEWS:
        assert (P['SMP'] / f'{v}.parquet').exists(), f'Thiếu mẫu {v} — chạy notebook 03b trước'
    return P

def say(msg):
    line = f'{datetime.datetime.now().strftime("%H:%M:%S")}  {msg}'
    print(line, flush=True)
    with open(P['LOG'], 'a') as fh:
        fh.write(line + '\n')

def load_view(v):
    d = pl.read_parquet(P['SMP'] / f'{v}.parquet')
    meta = json.load(open(P['SMP'] / f'{v}.json'))
    feats = meta['features']
    d = d.unique(subset=feats + ['y'], keep='first', maintain_order=True)      # loại trùng
    X = d.select(feats).to_numpy().astype('float64')
    X[~np.isfinite(X)] = np.nan
    X = np.clip(X, -3e38, 3e38).astype('float32')
    info = {'y': d['y'].to_numpy().astype(int),
            'client': d['k_client'].cast(pl.Utf8).to_numpy() if 'k_client' in d.columns else None,
            'session': d['k_session'].cast(pl.Utf8).to_numpy() if 'k_session' in d.columns else None,
            'cat': d['k_category'].cast(pl.Utf8).to_numpy() if 'k_category' in d.columns else None,
            't': d['t'].to_numpy() if 't' in d.columns else None}
    return X, info

# ---------------------------------------------------------------- vòng ngoài: chia test
def outer_folds(info, split, seed):
    from sklearn.model_selection import train_test_split, StratifiedGroupKFold
    y = info['y']; idx = np.arange(len(y))
    if split == 'row':
        tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=seed, stratify=y)
        return [(0, tr, te, '')]
    if split == 'client':
        g = info['client']
        kf = StratifiedGroupKFold(min(CLIENT_FOLDS, len(np.unique(g))), shuffle=True, random_state=seed)
        return [(k, tr, te, f'test_clients={len(np.unique(g[te]))}') for k, (tr, te) in enumerate(kf.split(idx, y, g))]
    if split == 'time':
        t = info['t']; ok = idx[~np.isnan(t)]
        cut = np.quantile(t[ok], 1 - TEST_SIZE)
        return [(0, ok[t[ok] <= cut], ok[t[ok] > cut], f'cut={pd.to_datetime(cut, unit="s")}')]
    if split == 'family':
        cat, ses = info['cat'], info['session']
        ben = sorted(np.unique(ses[cat == 'Benign']))
        out = []
        for k, fam in enumerate(FAMILIES):
            if not (cat == fam).any():
                continue
            hb = ben[k % len(ben)]
            hold = (cat == fam) | ((cat == 'Benign') & (ses == hb))
            out.append((k, idx[~hold], idx[hold], f'held_family={fam}'))
        return out
    raise ValueError(split)

# ---------------------------------------------------------------- phân hoạch client trên phần train
def natural_parts(tr, info):
    g = info['client'][tr]
    u, c = np.unique(g, return_counts=True)
    big = u[c >= MIN_CLIENT_ROWS]
    parts = [tr[g == x] for x in big]
    rest = tr[~np.isin(g, big)]
    if len(rest):
        parts.append(rest)          # client 'pool' gồm các thiết bị nhỏ
    return parts

def partition(tr, info, scheme, seed, n_clients=None):
    rng = np.random.default_rng(seed)
    y = info['y'][tr]
    if scheme == 'natural':
        return natural_parts(tr, info), 0
    K = n_clients if n_clients else K_CLIENTS
    if scheme == 'iid':
        perm = rng.permutation(tr)
        return [p for p in np.array_split(perm, K)], 0
    if scheme.startswith('dir'):
        alpha = float(scheme[3:])
        parts = [[] for _ in range(K)]
        for cls in np.unique(y):
            ids = rng.permutation(tr[y == cls])
            prop = rng.dirichlet([alpha] * K)
            cuts = (np.cumsum(prop) * len(ids)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(ids, cuts)):
                parts[k].extend(chunk.tolist())
        return [np.array(p, dtype=int) for p in parts if len(p) > 0], 0
    raise ValueError(scheme)

# ---------------------------------------------------------------- mô hình và FedAvg
def _torch():
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch, dev

def make_net(d_in):
    torch, _ = _torch()
    nn = torch.nn
    return nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

def local_train(net, X, y, epochs, seed):
    torch, dev = _torch()
    g = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(X); yt = torch.from_numpy(y.astype('float32'))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), BATCH):
            b = perm[i:i + BATCH]
            xb, yb = Xt[b].to(dev), yt[b].to(dev)
            opt.zero_grad()
            loss_fn(net(xb).squeeze(1), yb).backward()
            opt.step()
    return net

def predict(net, X):
    torch, dev = _torch()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(torch.sigmoid(net(torch.from_numpy(X[i:i + 8192]).to(dev)).squeeze(1)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])

def fedavg(Xtr, ytr, parts_local, d_in, seed):
    """parts_local: danh sách chỉ số (tương đối với Xtr) của từng client."""
    torch, dev = _torch()
    torch.manual_seed(seed)
    glob = make_net(d_in).to(dev)
    sizes = np.array([len(p) for p in parts_local], dtype=float)
    w = sizes / sizes.sum()
    for r in range(ROUNDS):
        states = []
        for k, p in enumerate(parts_local):
            loc = make_net(d_in).to(dev); loc.load_state_dict(glob.state_dict())
            local_train(loc, Xtr[p], ytr[p], LOCAL_EPOCHS, seed * 10_000 + r * 100 + k)
            states.append(loc.state_dict())
        new = {key: sum(w[k] * states[k][key] for k in range(len(states))) for key in states[0]}
        glob.load_state_dict(new)
    return glob

def central(Xtr, ytr, d_in, seed):
    torch, dev = _torch()
    torch.manual_seed(seed)
    net = make_net(d_in).to(dev)
    return local_train(net, Xtr, ytr, ROUNDS * LOCAL_EPOCHS, seed)

# ---------------------------------------------------------------- chỉ số
def metrics(y, p, clients=None):
    from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score,
                                 recall_score, confusion_matrix, roc_curve)
    yh = (p >= 0.5).astype(int)
    r = {'f1_macro': f1_score(y, yh, average='macro'), 'bal_acc': balanced_accuracy_score(y, yh),
         'recall': recall_score(y, yh, zero_division=0)}
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    r['fpr'] = fp / (fp + tn) if (fp + tn) else np.nan
    if len(np.unique(y)) == 2:
        r['auc'] = roc_auc_score(y, p)
        r['pr_auc_benign'] = average_precision_score(1 - y, 1 - p)
        fpr, tpr, _ = roc_curve(y, p)
        r['fpr_at_tpr95'] = float(fpr[np.argmax(tpr >= 0.95)])
    if clients is not None:     # độ phân tán FPR giữa các thiết bị trong tập test (thiết bị có ≥ 50 dòng benign)
        f = []
        for c in np.unique(clients):
            m = (clients == c) & (y == 0)
            if m.sum() >= 50:
                f.append(yh[m].mean())
        if f:
            r['fpr_client_median'] = float(np.median(f)); r['fpr_client_p90'] = float(np.quantile(f, 0.9))
            r['n_test_clients_benign'] = len(f)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}

def tune_threshold(y, p):
    """Ngưỡng tối đa balanced accuracy trên tập validation (rút từ train)."""
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return float(min(max(thr[j], 1e-6), 1 - 1e-6))

def tuned_metrics(y, p, thr):
    from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {'thr_tuned': round(thr, 4), 'f1_tuned': round(float(f1_score(y, yh, average='macro')), 4),
            'bal_acc_tuned': round(float(balanced_accuracy_score(y, yh)), 4),
            'fpr_tuned': round(float(fp / (fp + tn)), 4) if (fp + tn) else None}

# ---------------------------------------------------------------- chạy toàn bộ
def run_all(views=None):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import QuantileTransformer
    torch, dev = _torch()
    done = set(pd.read_csv(P['RES'])['run_id']) if P['RES'].exists() else set()
    say(f'===== {FL_VERSION}: thiết bị {dev} | đã có {len(done)} lần chạy =====')
    for v in (views or list(VIEWS)):
        X, info = load_view(v)
        say(f'{v}: {len(X):,} dòng sau loại trùng, {X.shape[1]} đặc trưng, tỷ lệ dương {info["y"].mean():.3f}')
        for split, seed in itertools.product(VIEWS[v], SEEDS):
            try:
                folds = outer_folds(info, split, seed)
            except Exception as e:
                say(f'❌ {v}|{split}|s{seed}: không chia được: {e}'); continue
            for k, tr, te, note in folds:
                jobs = ['central'] + PARTITIONS
                todo = [j for j in jobs if f'{v}|{split}|{j}|f{k}|s{seed}' not in done]
                if not todo:
                    continue
                if len(tr) < 100 or len(te) < 100 or len(np.unique(info['y'][tr])) < 2:
                    say(f'⚠️ {v}|{split}|f{k}|s{seed}: bỏ qua (train {len(tr)}, test {len(te)} dòng; {note})')
                    continue
                prep = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                     QuantileTransformer(n_quantiles=200, output_distribution='normal',
                                                         subsample=100_000, random_state=seed))
                from sklearn.model_selection import train_test_split
                try:
                    tr, va = train_test_split(tr, test_size=VAL_SHARE, random_state=seed, stratify=info['y'][tr])
                except ValueError:
                    tr, va = train_test_split(tr, test_size=VAL_SHARE, random_state=seed)
                Xtr = prep.fit_transform(X[tr]).astype('float32'); Xte = prep.transform(X[te]).astype('float32')
                Xva = prep.transform(X[va]).astype('float32')
                ytr, yte, yva = info['y'][tr], info['y'][te], info['y'][va]
                k_nat = len(natural_parts(tr, info)) if info['client'] is not None else K_CLIENTS
                cte = info['client'][te] if info['client'] is not None else None
                pos = {i: j for j, i in enumerate(tr)}
                for job in todo:
                    rid = f'{v}|{split}|{job}|f{k}|s{seed}'
                    t0 = time.time()
                    row = {'run_id': rid, 'view': v, 'split': split, 'partition': job, 'fold': k, 'seed': seed,
                           'n_train': len(tr), 'n_test': len(te), 'pos_test': round(float(yte.mean()), 4), 'note': note}
                    try:
                        if len(np.unique(ytr)) < 2:
                            raise RuntimeError('train chỉ 1 lớp')
                        if job == 'central':
                            net = central(Xtr, ytr, Xtr.shape[1], seed)
                            row.update({'n_clients': 1, 'dropped_train_rows': 0})
                        else:
                            parts, dropped = partition(tr, info, job, seed, n_clients=k_nat)
                            parts_local = [np.array([pos[i] for i in p]) for p in parts]
                            net = fedavg(Xtr, ytr, parts_local, Xtr.shape[1], seed)
                            sz = np.array([len(p) for p in parts])
                            pr = np.array([info['y'][p].mean() for p in parts])
                            row.update({'n_clients': len(parts), 'dropped_train_rows': dropped,
                                        'client_size_cv': round(float(sz.std() / sz.mean()), 3),
                                        'client_posrate_sd': round(float(pr.std()), 3),
                                        'clients_one_class': int(((pr == 0) | (pr == 1)).sum())})
                        thr = tune_threshold(yva, predict(net, Xva))
                        pte = predict(net, Xte)
                        row.update(metrics(yte, pte, cte if split == 'client' else None))
                        row.update(tuned_metrics(yte, pte, thr))
                        if len(np.unique(yte)) < 2:
                            row['note'] += ' | test chỉ 1 lớp'
                    except Exception as e:
                        row['note'] += f' | LỖI: {e}'[:300]
                        say(traceback.format_exc()[-800:])
                    row['fit_s'] = round(time.time() - t0, 1)
                    pd.DataFrame([row]).reindex(columns=COLS).to_csv(P['RES'], mode='a', index=False, header=not P['RES'].exists())
                    say(f'{rid}: F1={row.get("f1_macro")} AUC={row.get("auc")} FPR={row.get("fpr")} ({row["fit_s"]} s)')
    say('===== XONG =====')

def summary():
    r = pd.read_csv(P['RES'])
    met = [m for m in ['auc', 'f1_macro', 'bal_acc', 'fpr', 'fpr_at_tpr95', 'pr_auc_benign',
                       'f1_tuned', 'bal_acc_tuned', 'fpr_tuned', 'fpr_client_median', 'fpr_client_p90', 'n_clients'] if m in r]
    g = (r.groupby(['view', 'split', 'partition'])[met].agg(['mean', 'std']).round(4))
    g.columns = [f'{a}_{b}' for a, b in g.columns]
    g = g.reset_index()
    g['runs'] = r.groupby(['view', 'split', 'partition']).size().values
    g.to_csv(P['OUT'] / 'summary_by_condition.csv', index=False)
    # chênh lệch chính: (1) Dirichlet so với natural; (2) row so với các kiểu chia nghiêm ngặt; (3) FL so với central
    rows = []
    for (v, sp), s in g.groupby(['view', 'split']):
        base = s.set_index('partition')
        for a, b in [('dir0.5', 'natural'), ('dir0.1', 'natural'), ('iid', 'natural'), ('central', 'natural')]:
            if a in base.index and b in base.index:
                rows.append({'view': v, 'split': sp, 'compare': f'{a} − {b}',
                             'delta_f1': round(base.loc[a, 'f1_macro_mean'] - base.loc[b, 'f1_macro_mean'], 4),
                             'delta_fpr': round(base.loc[a, 'fpr_mean'] - base.loc[b, 'fpr_mean'], 4),
                             'delta_auc': round(base.loc[a, 'auc_mean'] - base.loc[b, 'auc_mean'], 4),
                             'delta_f1_tuned': round(base.loc[a, 'f1_tuned_mean'] - base.loc[b, 'f1_tuned_mean'], 4)})
    for (v, part), s in g.groupby(['view', 'partition']):
        base = s.set_index('split')
        if 'row' in base.index:
            for sp in [x for x in base.index if x != 'row']:
                rows.append({'view': v, 'split': f'row − {sp}', 'compare': part,
                             'delta_f1': round(base.loc['row', 'f1_macro_mean'] - base.loc[sp, 'f1_macro_mean'], 4),
                             'delta_fpr': round(base.loc['row', 'fpr_mean'] - base.loc[sp, 'fpr_mean'], 4),
                             'delta_auc': round(base.loc['row', 'auc_mean'] - base.loc[sp, 'auc_mean'], 4),
                             'delta_f1_tuned': round(base.loc['row', 'f1_tuned_mean'] - base.loc[sp, 'f1_tuned_mean'], 4)})
    d = pd.DataFrame(rows)
    d.to_csv(P['OUT'] / 'key_contrasts.csv', index=False)
    return g, d
