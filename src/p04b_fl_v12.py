"""
HMSRE_PERFID4IoT — p04b_fl_v12.py  (notebook 04b) · fl-v1.2 (06/11/2026)

Mục đích: củng cố kết luận R2 của fl-v1.1 (claude/41-P02-fl-v1.1-results.md) trước khi đóng băng P02 ngày 08/11.
Dùng lại toàn bộ hàm của p04_fl.py (fl-v1.1); file này KHÔNG sửa p04_fl.py.

Ba khối thí nghiệm (mỗi khối 5 seed, cùng tiền xử lý và cùng ngưỡng chọn trên validation như fl-v1.1):
  A. Seed: view {flow_B, ToN} × split {row, time} × {central, natural, iid, dir0.5}
     → khoảng tin cậy 95% cho ΔAUC ghép cặp theo seed (dir0.5 − natural, iid − natural, central − natural).
  B. Chẩn đoán natural ở split time (flow_B, ToN):
     natural_mixed  = natural nhưng BỎ các client chỉ có một lớp trong train (bỏ cả dòng của họ)
     natural_pool1c = natural nhưng GỘP mọi client một lớp thành một client chung (giữ đủ dòng)
     + ghi độ mới của test: tỷ lệ dòng test thuộc thiết bị không có trong train, thuộc thiết bị một lớp trong train.
  C. FedProx (μ = PROX_MU) cho natural và dir0.5 ở split time (flow_B, ToN): FedAvg kém hay do dữ liệu?
Đầu vào: mẫu eval-v1.1. Đầu ra: 05_results/p04/fl-v1.2/ (results.csv, contrasts_ci.csv, diagnostics.csv, run_log.txt).
"""
import time, itertools, traceback, pathlib
import numpy as np
import pandas as pd
import p04_fl as F

FL_VERSION = 'fl-v1.2'
SEEDS = [0, 1, 2, 3, 4]
PROX_MU = 0.01
BLOCK_A = {'iotdiad_flow_B': ['row', 'time'], 'ton_iot': ['row', 'time']}
BLOCK_A_JOBS = ['central', 'natural', 'iid', 'dir0.5']
BLOCK_BC = {'iotdiad_flow_B': ['time'], 'ton_iot': ['time']}
BLOCK_B_JOBS = ['natural_mixed', 'natural_pool1c']
BLOCK_C_JOBS = ['natural_prox', 'dir0.5_prox']
EXTRA = ['block', 'test_rows_unseen_device', 'test_rows_oneclass_device', 'n_clients_dropped', 'rows_dropped']
COLS = F.COLS[:-2] + EXTRA + ['fit_s', 'note']

def init(base):
    F.init(base)                                    # kiểm tra mẫu eval-v1.1, tạo đường dẫn
    out = pathlib.Path(f'{base}/05_results/p04/{FL_VERSION}')
    out.mkdir(parents=True, exist_ok=True)
    F.P.update({'OUT': out, 'RES': out / 'results.csv', 'LOG': out / 'run_log.txt'})
    return F.P

say = lambda m: F.say(m)

class Skip(Exception):
    """Lần chạy không áp dụng được (ghi 'BỎ QUA', không phải lỗi)."""

# ---------------------------------------------------------------- biến thể phân hoạch natural
def natural_variants(tr, info, kind):
    parts = F.natural_parts(tr, info)
    y = info['y']
    one = [p for p in parts if len(np.unique(y[p])) == 1]
    mixed = [p for p in parts if len(np.unique(y[p])) == 2]
    if kind == 'natural_mixed':
        return mixed, len(one), int(sum(len(p) for p in one))
    if kind == 'natural_pool1c':
        return mixed + ([np.concatenate(one)] if one else []), len(one), 0
    raise ValueError(kind)

# ---------------------------------------------------------------- FedProx
def fedprox(Xtr, ytr, parts_local, d_in, seed, mu=PROX_MU):
    torch, dev = F._torch()
    torch.manual_seed(seed)
    glob = F.make_net(d_in).to(dev)
    w = np.array([len(p) for p in parts_local], dtype=float); w /= w.sum()
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for r in range(F.ROUNDS):
        g0 = [p.detach().clone() for p in glob.parameters()]
        states = []
        for k, p in enumerate(parts_local):
            loc = F.make_net(d_in).to(dev); loc.load_state_dict(glob.state_dict())
            opt = torch.optim.Adam(loc.parameters(), lr=F.LR)
            gen = torch.Generator().manual_seed(seed * 10_000 + r * 100 + k)
            Xt = torch.from_numpy(Xtr[p]); yt = torch.from_numpy(ytr[p].astype('float32'))
            loc.train()
            for _ in range(F.LOCAL_EPOCHS):
                perm = torch.randperm(len(Xt), generator=gen)
                for i in range(0, len(Xt), F.BATCH):
                    b = perm[i:i + F.BATCH]
                    xb, yb = Xt[b].to(dev), yt[b].to(dev)
                    opt.zero_grad()
                    prox = sum(((a - c) ** 2).sum() for a, c in zip(loc.parameters(), g0))
                    (loss_fn(loc(xb).squeeze(1), yb) + mu / 2 * prox).backward()
                    opt.step()
            states.append(loc.state_dict())
        glob.load_state_dict({key: sum(w[k] * states[k][key] for k in range(len(states))) for key in states[0]})
    return glob

# ---------------------------------------------------------------- chạy
def _jobs(v, split):
    out = []
    if split in BLOCK_A.get(v, []):
        out += [('A', j) for j in BLOCK_A_JOBS]
    if split in BLOCK_BC.get(v, []):
        out += [('B', j) for j in BLOCK_B_JOBS] + [('C', j) for j in BLOCK_C_JOBS]
    return out

def run_all():
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.model_selection import train_test_split
    torch, dev = F._torch()
    P = F.P
    done = set(pd.read_csv(P['RES'])['run_id']) if P['RES'].exists() else set()
    say(f'===== {FL_VERSION}: thiết bị {dev} | đã có {len(done)} lần chạy =====')
    diag = []
    views = sorted(set(BLOCK_A) | set(BLOCK_BC))
    for v in views:
        X, info = F.load_view(v)
        say(f'{v}: {len(X):,} dòng, {X.shape[1]} đặc trưng')
        splits = sorted(set(BLOCK_A.get(v, [])) | set(BLOCK_BC.get(v, [])))
        for split, seed in itertools.product(splits, SEEDS):
            for k, tr, te, note in F.outer_folds(info, split, seed):
                jobs = _jobs(v, split)
                todo = [(b, j) for b, j in jobs if f'{v}|{split}|{j}|f{k}|s{seed}' not in done]
                if not todo:
                    continue
                if len(tr) < 100 or len(te) < 100 or len(np.unique(info['y'][tr])) < 2:
                    say(f'⚠️ {v}|{split}|f{k}|s{seed}: bỏ qua'); continue
                prep = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                     QuantileTransformer(n_quantiles=200, output_distribution='normal',
                                                         subsample=100_000, random_state=seed))
                try:
                    tr, va = train_test_split(tr, test_size=F.VAL_SHARE, random_state=seed, stratify=info['y'][tr])
                except ValueError:
                    tr, va = train_test_split(tr, test_size=F.VAL_SHARE, random_state=seed)
                Xtr = prep.fit_transform(X[tr]).astype('float32'); Xte = prep.transform(X[te]).astype('float32')
                Xva = prep.transform(X[va]).astype('float32')
                ytr, yte, yva = info['y'][tr], info['y'][te], info['y'][va]
                pos = {i: j for j, i in enumerate(tr)}
                k_nat = len(F.natural_parts(tr, info))
                # độ mới của tập test (theo thiết bị)
                gtr, gte = info['client'][tr], info['client'][te]
                one_dev = [c for c in np.unique(gtr) if len(np.unique(info['y'][tr][gtr == c])) == 1]
                nov = {'test_rows_unseen_device': round(float((~np.isin(gte, gtr)).mean()), 4),
                       'test_rows_oneclass_device': round(float(np.isin(gte, one_dev).mean()), 4)}
                diag.append({'view': v, 'split': split, 'fold': k, 'seed': seed, 'n_train_devices': len(np.unique(gtr)),
                             'n_oneclass_devices': len(one_dev), **nov})
                for blk, job in todo:
                    rid = f'{v}|{split}|{job}|f{k}|s{seed}'
                    t0 = time.time()
                    row = {'run_id': rid, 'view': v, 'split': split, 'partition': job, 'fold': k, 'seed': seed,
                           'block': blk, 'n_train': len(tr), 'n_test': len(te), 'pos_test': round(float(yte.mean()), 4),
                           'note': note, **nov}
                    try:
                        if job == 'central':
                            net = F.central(Xtr, ytr, Xtr.shape[1], seed); row['n_clients'] = 1
                        else:
                            if job in ('natural', 'iid', 'dir0.5'):
                                parts, _ = F.partition(tr, info, job, seed, n_clients=k_nat); nd, rd = 0, 0
                            elif job in BLOCK_B_JOBS:
                                parts, nd, rd = natural_variants(tr, info, job)
                            elif job == 'natural_prox':
                                parts, _ = F.partition(tr, info, 'natural', seed); nd, rd = 0, 0
                            elif job == 'dir0.5_prox':
                                parts, _ = F.partition(tr, info, 'dir0.5', seed, n_clients=k_nat); nd, rd = 0, 0
                            parts = [p for p in parts if len(p)]
                            if not parts:
                                raise Skip('BỎ QUA: không còn client hai lớp')
                            loc = [np.array([pos[i] for i in p]) for p in parts]
                            fit = fedprox if job.endswith('_prox') else F.fedavg
                            net = fit(Xtr, ytr, loc, Xtr.shape[1], seed)
                            sz = np.array([len(p) for p in parts]); pr = np.array([info['y'][p].mean() for p in parts])
                            row.update({'n_clients': len(parts), 'n_clients_dropped': nd, 'rows_dropped': rd,
                                        'client_size_cv': round(float(sz.std() / sz.mean()), 3),
                                        'client_posrate_sd': round(float(pr.std()), 3),
                                        'clients_one_class': int(((pr == 0) | (pr == 1)).sum())})
                        thr = F.tune_threshold(yva, F.predict(net, Xva))
                        pte = F.predict(net, Xte)
                        row.update(F.metrics(yte, pte, None))
                        row.update(F.tuned_metrics(yte, pte, thr))
                    except Skip as e:
                        row['note'] += f' | {e}'
                    except Exception as e:
                        row['note'] += f' | LỖI: {e}'[:300]
                        say(traceback.format_exc()[-800:])
                    row['fit_s'] = round(time.time() - t0, 1)
                    pd.DataFrame([row]).reindex(columns=COLS).to_csv(P['RES'], mode='a', index=False, header=not P['RES'].exists())
                    say(f'{rid}: AUC={row.get("auc")} F1tuned={row.get("f1_tuned")} ({row["fit_s"]} s)')
    if diag:
        dp = P['OUT'] / 'diagnostics.csv'
        pd.DataFrame(diag).to_csv(dp, mode='a', index=False, header=not dp.exists())
    say('===== XONG =====')

# ---------------------------------------------------------------- tổng hợp có khoảng tin cậy
def summary():
    from scipy import stats
    P = F.P
    r = pd.read_csv(P['RES'])
    r = r[~r['note'].fillna('').str.contains('LỖI')]
    met = ['auc', 'f1_tuned', 'bal_acc_tuned', 'fpr_tuned', 'fpr_at_tpr95', 'f1_macro']
    g = r.groupby(['view', 'split', 'partition'])[met].agg(['mean', 'std', 'count']).round(4)
    g.columns = [f'{a}_{b}' for a, b in g.columns]
    g.reset_index().to_csv(P['OUT'] / 'summary_by_condition.csv', index=False)
    pairs = [('dir0.5', 'natural'), ('iid', 'natural'), ('central', 'natural'), ('central', 'dir0.5'),
             ('natural_mixed', 'natural'), ('natural_pool1c', 'natural'), ('natural_prox', 'natural'),
             ('dir0.5_prox', 'dir0.5'), ('dir0.5_prox', 'natural_prox')]
    rows = []
    for (v, sp), s in r.groupby(['view', 'split']):
        w = s.pivot_table(index=['fold', 'seed'], columns='partition', values=met)
        for a, b in pairs:
            for m in ['auc', 'f1_tuned', 'bal_acc_tuned']:
                if (m, a) not in w or (m, b) not in w:
                    continue
                d = (w[(m, a)] - w[(m, b)]).dropna()
                if len(d) < 2:
                    continue
                se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.975, len(d) - 1)
                p = stats.wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
                rows.append({'view': v, 'split': sp, 'contrast': f'{a} − {b}', 'metric': m, 'n_pairs': len(d),
                             'mean_delta': round(d.mean(), 4), 'ci95_low': round(d.mean() - t * se, 4),
                             'ci95_high': round(d.mean() + t * se, 4), 'n_positive': int((d > 0).sum()),
                             'wilcoxon_p': round(p, 4) if p == p else None})
    c = pd.DataFrame(rows)
    c.to_csv(P['OUT'] / 'contrasts_ci.csv', index=False)
    return g, c
