"""
P10 — p10_fl_v13.py  (notebook 06_P10_fl_v13) · fl-v1.3 (13/11/2026)

Bài P10: "Dirichlet Is Not a Device: Synthetic Client Partitions Hide the Cost of Federated Intrusion Detection in IoT".
Mục đích: trả lời trước 3 câu hỏi reviewer (claude/46-P02-P10-split-plan.md §2) bằng thí nghiệm có khoảng tin cậy.
Dùng lại hàm của p04_fl.py (fl-v1.1) và fedprox của p04b_fl_v12.py; KHÔNG sửa hai file đó.

Ba khối (mỗi khối 5 seed; tiền xử lý, validation 10%, ngưỡng tuned như fl-v1.1/v1.2):
  T. Nhiều mốc cắt thời gian (forward-chaining): train = dòng có t ≤ quantile q; test = cửa sổ KẾ TIẾP rộng 20%
     (q, q+0,2]; q ∈ {0,6; 0,7; 0,8}. Phân hoạch: central, natural, iid, dir0.1, dir0.5.
     → Hỏi: khoảng chênh dir − natural có còn ở mọi mốc cắt, kể cả Dirichlet rất lệch (α = 0,1)?
  M. Phương pháp FL chống non-IID, ở q = 0,7:
       FedProx μ ∈ {0,01; 0,1; 1}          cho natural và dir0.5
       natural_ft    : FedAvg + fine-tune cục bộ 1 epoch; mỗi dòng test được chấm bởi mô hình của thiết bị đó
       natural_bnavg : MLP có BatchNorm, FedAvg toàn bộ (đối chứng kiến trúc cho FedBN)
       natural_fedbn : FedBN — BN giữ cục bộ theo client; dòng test chấm bằng BN của thiết bị đó
     Thiết bị nằm trong client 'pool' dùng mô hình của pool; thiết bị chưa thấy dùng mô hình global.
     Cá nhân hoá chỉ định nghĩa được với natural: client Dirichlet không phải thiết bị nên không gán được dòng test.
     → Hỏi: phương pháp nào thu hẹp khoảng chênh (gap closure = (M − natural) / (dir0.5 − natural))?
  L. Mô hình lớn hơn (MLP 256-128-64), q = 0,7: central, natural, dir0.5. → Hỏi: khoảng chênh có do mô hình quá nhỏ?

fl-v1.3b (13/11/2026) — thêm 2 khối, ghi CHUNG vào 05_results/p10/fl-v1.3/ để ghép cặp với các lần chạy cũ
(run_id cũ không đổi nên các lần đã xong được bỏ qua):
  B. Đối chứng BatchNorm ở 3 mốc cắt: central_bn, natural_bnavg, iid_bnavg, dir0.5_bnavg
     → khoảng chênh dir0.5 − natural có còn khi CẢ HAI phía dùng MLP-BN?
  P. Kiểm chứng giả thuyết "client một lớp làm cá nhân hoá sụp" (q = 0,7):
     natural_ft2    = như natural_ft nhưng KHÔNG fine-tune client chỉ có một lớp; thiết bị của client đó dùng mô hình global
     natural_fedbn2 = như natural_fedbn nhưng thiết bị thuộc client một lớp dùng BN trung bình (mô hình global)
Sửa so với fl-v1.2: mã hoá k_client thành số nguyên ngay khi nạp (np.isin/np.unique trên mảng chuỗi làm bản CPU chậm 6 giờ);
ánh xạ chỉ số train bằng mảng nghịch đảo thay cho dict.
Đầu vào: mẫu eval-v1.1 (05_results/p03/eval-v1.1/samples/). Đầu ra: 05_results/p10/fl-v1.3/
  results.csv, contrasts_ci.csv, contrasts_pooled.csv, gap_closure.csv, diagnostics.csv, summary_by_condition.csv, run_log.txt
"""
import time, itertools, traceback, pathlib, copy
import numpy as np
import pandas as pd
import p04_fl as F
import p04b_fl_v12 as G

FL_VERSION = 'fl-v1.3'          # thư mục kết quả dùng chung cho fl-v1.3 và fl-v1.3b
CODE_VERSION = 'fl-v1.3b'
SEEDS = [0, 1, 2, 3, 4]
VIEWS = ['iotdiad_flow_B', 'ton_iot']
CUTS = [0.6, 0.7, 0.8]
WINDOW = 0.2
M_CUT = 0.7
BLOCK_T = ['central', 'natural', 'iid', 'dir0.1', 'dir0.5']
MUS = [0.01, 0.1, 1.0]
BLOCK_M = ([f'natural_prox{m:g}' for m in MUS] + [f'dir0.5_prox{m:g}' for m in MUS]
           + ['natural_ft', 'natural_bnavg', 'natural_fedbn'])
BLOCK_L = ['central_L', 'natural_L', 'dir0.5_L']
BLOCK_B = ['central_bn', 'natural_bnavg', 'iid_bnavg', 'dir0.5_bnavg']
BLOCK_P = ['natural_ft2', 'natural_fedbn2']
FT_EPOCHS = 1
EXTRA = ['block', 'cut', 'test_rows_unseen_device', 'test_rows_pool_device', 'test_rows_oneclass_device',
         'n_test_devices_eval']
COLS = F.COLS[:-2] + EXTRA + ['fit_s', 'note']
P = F.P

def init(base):
    F.init(base)
    out = pathlib.Path(f'{base}/05_results/p10/{FL_VERSION}')
    out.mkdir(parents=True, exist_ok=True)
    F.P.update({'OUT': out, 'RES': out / 'results.csv', 'LOG': out / 'run_log.txt'})
    return F.P

say = lambda m: F.say(m)

# ---------------------------------------------------------------- nạp dữ liệu (client → số nguyên)
def load_view(v):
    X, info = F.load_view(v)
    codes, uniq = pd.factorize(pd.Series(info['client']).fillna('NA'))
    info['client'] = codes.astype(np.int64)
    info['client_names'] = np.asarray(uniq)
    return X, info

def time_fold(info, q):
    t = info['t']; idx = np.arange(len(t)); ok = idx[~np.isnan(t)]
    lo = np.quantile(t[ok], q); hi = np.quantile(t[ok], min(q + WINDOW, 1.0))
    tr = ok[t[ok] <= lo]
    te = ok[(t[ok] > lo) & (t[ok] <= hi)]
    return tr, te, f'cut={pd.to_datetime(lo, unit="s")} → {pd.to_datetime(hi, unit="s")}'

# ---------------------------------------------------------------- mô hình
def make_net_L(d_in):
    torch, _ = F._torch(); nn = torch.nn
    return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

def make_net_bn(d_in):
    torch, _ = F._torch(); nn = torch.nn
    return nn.Sequential(nn.Linear(d_in, 64), nn.BatchNorm1d(64), nn.ReLU(),
                         nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 1))

BN_PREFIX = ('1.', '4.')        # chỉ số các lớp BatchNorm trong make_net_bn

def _with_net(maker, fn, *a, **k):
    """Chạy hàm của F với kiến trúc khác (F.fedavg/F.central gọi F.make_net lúc chạy)."""
    old = F.make_net; F.make_net = maker
    try:
        return fn(*a, **k)
    finally:
        F.make_net = old

def local_train_bn(net, X, y, epochs, seed):
    """Như F.local_train nhưng bỏ batch < 2 dòng (BatchNorm cần ≥ 2)."""
    torch, dev = F._torch()
    g = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(X); yt = torch.from_numpy(y.astype('float32'))
    opt = torch.optim.Adam(net.parameters(), lr=F.LR); loss_fn = torch.nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), F.BATCH):
            b = perm[i:i + F.BATCH]
            if len(b) < 2:
                continue
            opt.zero_grad(); loss_fn(net(Xt[b].to(dev)).squeeze(1), yt[b].to(dev)).backward(); opt.step()
    return net

def fed_bn(Xtr, ytr, parts_local, d_in, seed, local_bn):
    """local_bn=False: FedAvg trên MLP-BN (natural_bnavg). True: FedBN (BN không gộp, giữ theo client).
    Trả về (mô hình global, danh sách state BN của từng client hoặc None)."""
    torch, dev = F._torch()
    torch.manual_seed(seed)
    glob = make_net_bn(d_in).to(dev)
    w = np.array([len(p) for p in parts_local], dtype=float); w /= w.sum()
    is_bn = lambda key: key.startswith(BN_PREFIX)
    bn_states = [{k: v.clone() for k, v in glob.state_dict().items() if is_bn(k)} for _ in parts_local]
    for r in range(F.ROUNDS):
        states = []
        for k, p in enumerate(parts_local):
            loc = make_net_bn(d_in).to(dev); sd = copy.deepcopy(glob.state_dict())
            if local_bn:
                sd.update(bn_states[k])
            loc.load_state_dict(sd)
            local_train_bn(loc, Xtr[p], ytr[p], F.LOCAL_EPOCHS, seed * 10_000 + r * 100 + k)
            s = loc.state_dict(); states.append(s)
            if local_bn:
                bn_states[k] = {kk: vv.clone() for kk, vv in s.items() if is_bn(kk)}
        new = {}
        for key in states[0]:
            if states[0][key].dtype in (torch.long, torch.int64):      # num_batches_tracked
                new[key] = states[0][key]
            else:
                new[key] = sum(w[k] * states[k][key] for k in range(len(states)))
        glob.load_state_dict(new)        # với FedBN, BN của glob = trung bình BN client (dùng cho thiết bị chưa thấy)
    return glob, (bn_states if local_bn else None)

# ---------------------------------------------------------------- chấm điểm theo thiết bị (cá nhân hoá)
def device_owner(info, tr_abs, parts_abs):
    """Ánh xạ mã thiết bị → chỉ số client natural (thiết bị lớn → client riêng; thiết bị nhỏ → client pool)."""
    owner = {}
    for k, p in enumerate(parts_abs):
        for c in np.unique(info['client'][p]):
            owner[int(c)] = k
    return owner

def score_personal(models, glob, owner, X, devs):
    """models: danh sách mô hình theo client. Dòng thuộc thiết bị chưa thấy → mô hình global."""
    out = np.empty(len(X), dtype='float32')
    which = np.array([owner.get(int(d), -1) for d in devs])
    for k in np.unique(which):
        m = which == k
        out[m] = F.predict(glob if k < 0 else models[k], X[m])
    return out

def personal_ft(glob, Xtr, ytr, parts_local, seed, skip=()):
    """skip: chỉ số client không fine-tune (giữ mô hình global)."""
    torch, dev = F._torch()
    models = []
    for k, p in enumerate(parts_local):
        loc = copy.deepcopy(glob)
        if k not in skip:
            F.local_train(loc, Xtr[p], ytr[p], FT_EPOCHS, seed * 7_777 + k)
        models.append(loc)
    return models

def central_bn(Xtr, ytr, d_in, seed):
    torch, dev = F._torch()
    torch.manual_seed(seed)
    net = make_net_bn(d_in).to(dev)
    return local_train_bn(net, Xtr, ytr, F.ROUNDS * F.LOCAL_EPOCHS, seed)

def personal_bn(glob, bn_states):
    models = []
    for s in bn_states:
        m = copy.deepcopy(glob); sd = m.state_dict(); sd.update(s); m.load_state_dict(sd); models.append(m)
    return models

# ---------------------------------------------------------------- chạy
def _plan(blocks):
    """Danh sách (block, cut, job)."""
    out = []
    if 'T' in blocks:
        out += [('T', q, j) for q in CUTS for j in BLOCK_T]
    if 'M' in blocks:
        out += [('M', M_CUT, j) for j in BLOCK_M]
    if 'L' in blocks:
        out += [('L', M_CUT, j) for j in BLOCK_L]
    if 'B' in blocks:
        out += [('B', q, j) for q in CUTS for j in BLOCK_B]
    if 'P' in blocks:
        out += [('P', M_CUT, j) for j in BLOCK_P]
    return out

def run_all(blocks=('T', 'M', 'L'), views=None):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.model_selection import train_test_split
    torch, dev = F._torch()
    done = set(pd.read_csv(P['RES'])['run_id']) if P['RES'].exists() else set()
    say(f'===== {CODE_VERSION}: thiết bị {dev} | khối {list(blocks)} | đã có {len(done)} lần chạy =====')
    plan = _plan(blocks)
    for v in (views or VIEWS):
        X, info = load_view(v)
        say(f'{v}: {len(X):,} dòng, {X.shape[1]} đặc trưng, {len(info["client_names"])} thiết bị')
        for q, seed in itertools.product(sorted({c for _, c, _ in plan}), SEEDS):
            todo = [(b, j) for b, c, j in plan if c == q and f'{v}|q{q:g}|{j}|s{seed}' not in done]
            if not todo:
                continue
            tr, te, note = time_fold(info, q)
            if len(tr) < 100 or len(te) < 100 or len(np.unique(info['y'][tr])) < 2:
                say(f'⚠️ {v}|q{q:g}|s{seed}: bỏ qua (train {len(tr)}, test {len(te)})'); continue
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
            inv = np.full(len(X), -1, dtype=np.int64); inv[tr] = np.arange(len(tr))
            nat = F.natural_parts(tr, info); k_nat = len(nat)
            owner = device_owner(info, tr, nat)
            oc = {k for k, p in enumerate(nat) if len(np.unique(info['y'][p])) == 1}     # client natural chỉ một lớp
            owner2 = {d: (k if k not in oc else -1) for d, k in owner.items()}
            gtr, gte, gva = info['client'][tr], info['client'][te], info['client'][va]
            one_dev = [c for c in np.unique(gtr) if len(np.unique(info['y'][tr][gtr == c])) == 1]
            big = {int(np.unique(info['client'][p])[0]) for p in nat if len(np.unique(info['client'][p])) == 1}
            nov = {'test_rows_unseen_device': round(float((~np.isin(gte, gtr)).mean()), 4),
                   'test_rows_pool_device': round(float((np.isin(gte, gtr) & ~np.isin(gte, list(big))).mean()), 4),
                   'test_rows_oneclass_device': round(float(np.isin(gte, one_dev).mean()), 4)}
            dp = P['OUT'] / 'diagnostics.csv'
            pd.DataFrame([{'view': v, 'cut': q, 'seed': seed, 'n_train': len(tr), 'n_test': len(te),
                           'pos_train': round(float(ytr.mean()), 4), 'pos_test': round(float(yte.mean()), 4),
                           'n_train_devices': len(np.unique(gtr)), 'n_natural_clients': k_nat,
                           'n_oneclass_devices': len(one_dev), 'note': note, **nov}]).to_csv(
                dp, mode='a', index=False, header=not dp.exists())
            for blk, job in todo:
                rid = f'{v}|q{q:g}|{job}|s{seed}'
                t0 = time.time()
                row = {'run_id': rid, 'view': v, 'split': 'time', 'partition': job, 'fold': 0, 'seed': seed,
                       'block': blk, 'cut': q, 'n_train': len(tr), 'n_test': len(te),
                       'pos_test': round(float(yte.mean()), 4), 'note': note, **nov}
                try:
                    base = job[:-2] if job.endswith('_L') else job
                    if base == 'central_bn':
                        net = central_bn(Xtr, ytr, Xtr.shape[1], seed); row['n_clients'] = 1
                        pva, pte = F.predict(net, Xva), F.predict(net, Xte)
                    elif base == 'central':
                        net = (_with_net(make_net_L, F.central, Xtr, ytr, Xtr.shape[1], seed) if job.endswith('_L')
                               else F.central(Xtr, ytr, Xtr.shape[1], seed))
                        row['n_clients'] = 1
                        pva, pte = F.predict(net, Xva), F.predict(net, Xte)
                    else:
                        scheme = 'natural' if base.startswith('natural') else base.split('_')[0]
                        parts = nat if scheme == 'natural' else F.partition(tr, info, scheme, seed, n_clients=k_nat)[0]
                        parts = [p for p in parts if len(p)]
                        loc = [inv[p] for p in parts]
                        if '_prox' in base:
                            mu = float(base.split('_prox')[1])
                            net = G.fedprox(Xtr, ytr, loc, Xtr.shape[1], seed, mu=mu)
                            pva, pte = F.predict(net, Xva), F.predict(net, Xte)
                        elif base in ('natural_ft', 'natural_ft2'):
                            glob = F.fedavg(Xtr, ytr, loc, Xtr.shape[1], seed)
                            two = base == 'natural_ft2'
                            models = personal_ft(glob, Xtr, ytr, loc, seed, skip=oc if two else ())
                            own = owner2 if two else owner
                            pva, pte = score_personal(models, glob, own, Xva, gva), score_personal(models, glob, own, Xte, gte)
                            if two:
                                row['note'] += f' | bỏ qua {len(oc)} client một lớp'
                        elif base.endswith(('_bnavg', '_fedbn', '_fedbn2')):
                            local = base.endswith(('_fedbn', '_fedbn2'))
                            glob, bns = fed_bn(Xtr, ytr, loc, Xtr.shape[1], seed, local_bn=local)
                            if bns is None:
                                pva, pte = F.predict(glob, Xva), F.predict(glob, Xte)
                            else:
                                models = personal_bn(glob, bns)
                                own = owner2 if base.endswith('_fedbn2') else owner
                                pva, pte = score_personal(models, glob, own, Xva, gva), score_personal(models, glob, own, Xte, gte)
                        else:
                            fit = (lambda *a: _with_net(make_net_L, F.fedavg, *a)) if job.endswith('_L') else F.fedavg
                            net = fit(Xtr, ytr, loc, Xtr.shape[1], seed)
                            pva, pte = F.predict(net, Xva), F.predict(net, Xte)
                        sz = np.array([len(p) for p in parts]); pr = np.array([info['y'][p].mean() for p in parts])
                        row.update({'n_clients': len(parts), 'dropped_train_rows': 0,
                                    'client_size_cv': round(float(sz.std() / sz.mean()), 3),
                                    'client_posrate_sd': round(float(pr.std()), 3),
                                    'clients_one_class': int(((pr == 0) | (pr == 1)).sum())})
                    thr = F.tune_threshold(yva, pva)
                    m = F.metrics(yte, pte, gte)            # kèm FPR theo thiết bị (thiết bị có ≥ 50 dòng benign)
                    row.update(m); row['n_test_devices_eval'] = m.get('n_test_clients_benign')
                    row.update(F.tuned_metrics(yte, pte, thr))
                except Exception as e:
                    row['note'] += f' | LỖI: {e}'[:300]
                    say(traceback.format_exc()[-800:])
                row['fit_s'] = round(time.time() - t0, 1)
                pd.DataFrame([row]).reindex(columns=COLS).to_csv(P['RES'], mode='a', index=False, header=not P['RES'].exists())
                say(f'{rid}: AUC={row.get("auc")} balacc_tuned={row.get("bal_acc_tuned")} '
                    f'FPRp90={row.get("fpr_client_p90")} ({row["fit_s"]} s)')
    say('===== XONG =====')

# ---------------------------------------------------------------- tổng hợp
def _ci(d):
    from scipy import stats
    d = d.dropna()
    if len(d) < 2:
        return None
    se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.975, len(d) - 1)
    return len(d), d.mean(), d.mean() - t * se, d.mean() + t * se, int((d > 0).sum())

PAIRS_T = [('dir0.5', 'natural'), ('dir0.1', 'natural'), ('iid', 'natural'), ('central', 'natural'), ('central', 'dir0.5'),
           ('dir0.5', 'dir0.1')]
PAIRS_M = ([(f'natural_prox{m:g}', 'natural') for m in MUS] + [(f'dir0.5_prox{m:g}', f'natural_prox{m:g}') for m in MUS]
           + [('natural_ft', 'natural'), ('natural_bnavg', 'natural'), ('natural_fedbn', 'natural_bnavg'),
              ('natural_fedbn', 'natural'), ('dir0.5', 'natural_ft'), ('dir0.5', 'natural_fedbn')])
PAIRS_L = [('dir0.5_L', 'natural_L'), ('central_L', 'natural_L'), ('natural_L', 'natural')]
PAIRS_B = [('dir0.5_bnavg', 'natural_bnavg'), ('iid_bnavg', 'natural_bnavg'), ('central_bn', 'natural_bnavg'),
           ('central_bn', 'dir0.5_bnavg'), ('natural_bnavg', 'natural'), ('dir0.5_bnavg', 'dir0.5'), ('central_bn', 'central')]
PAIRS_P = [('natural_ft2', 'natural'), ('natural_fedbn2', 'natural'), ('natural_ft2', 'natural_ft'),
           ('natural_fedbn2', 'natural_fedbn'), ('dir0.5', 'natural_ft2'), ('dir0.5', 'natural_fedbn2')]
METRICS = ['auc', 'bal_acc_tuned', 'fpr_client_p90', 'fpr_at_tpr95']

def summary():
    r = pd.read_csv(P['RES'])
    r = r[~r['note'].fillna('').str.contains('LỖI')]
    met = [m for m in METRICS + ['f1_tuned', 'fpr_tuned', 'fpr_client_median'] if m in r]
    g = r.groupby(['view', 'cut', 'partition'])[met].agg(['mean', 'std', 'count']).round(4)
    g.columns = [f'{a}_{b}' for a, b in g.columns]
    g.reset_index().to_csv(P['OUT'] / 'summary_by_condition.csv', index=False)
    rows, pooled, close = [], [], []
    for (v, q), s in r.groupby(['view', 'cut']):
        w = s.pivot_table(index='seed', columns='partition', values=met)
        for a, b in PAIRS_T + PAIRS_M + PAIRS_L + PAIRS_B + PAIRS_P:
            for m in METRICS:
                if (m, a) in w and (m, b) in w:
                    c = _ci(w[(m, a)] - w[(m, b)])
                    if c:
                        rows.append({'view': v, 'cut': q, 'contrast': f'{a} − {b}', 'metric': m, 'n_pairs': c[0],
                                     'mean_delta': round(c[1], 4), 'ci95_low': round(c[2], 4), 'ci95_high': round(c[3], 4),
                                     'n_positive': c[4]})
        # gap closure: phần khoảng chênh dir0.5 − natural mà phương pháp M lấy lại được
        if ('auc', 'dir0.5') in w and ('auc', 'natural') in w:
            gap = w[('auc', 'dir0.5')] - w[('auc', 'natural')]
            for mth in [j for j in BLOCK_M + BLOCK_P if j.startswith('natural')]:
                if ('auc', mth) in w:
                    gain = w[('auc', mth)] - w[('auc', 'natural')]
                    c = _ci(gain)
                    if c:
                        close.append({'view': v, 'cut': q, 'method': mth, 'gap_auc': round(gap.mean(), 4),
                                      'gain_auc': round(c[1], 4), 'gain_ci95': f'[{c[2]:.4f}; {c[3]:.4f}]',
                                      'closure_share': round(c[1] / gap.mean(), 3) if gap.mean() else None})
    # gộp qua các mốc cắt: trung bình Δ theo seed qua 3 mốc, rồi CI qua seed
    for v, s in r.groupby('view'):
        w = s.pivot_table(index=['seed', 'cut'], columns='partition', values=METRICS)
        for a, b in PAIRS_T + PAIRS_B:
            for m in METRICS:
                if (m, a) in w and (m, b) in w:
                    dd = (w[(m, a)] - w[(m, b)]).dropna()
                    cuts = sorted(dd.index.get_level_values('cut').unique())
                    if len(cuts) < 2:          # chỉ gộp khi có từ 2 mốc cắt trở lên
                        continue
                    d = dd.groupby(level='seed').mean()
                    c = _ci(d)
                    if c:
                        pooled.append({'view': v, 'cuts': '+'.join(f'{x:g}' for x in cuts),
                                       'contrast': f'{a} − {b}', 'metric': m, 'n_seeds': c[0], 'mean_delta': round(c[1], 4),
                                       'ci95_low': round(c[2], 4), 'ci95_high': round(c[3], 4), 'n_positive': c[4]})
    c1, c2, c3 = pd.DataFrame(rows), pd.DataFrame(pooled), pd.DataFrame(close)
    c1.to_csv(P['OUT'] / 'contrasts_ci.csv', index=False)
    c2.to_csv(P['OUT'] / 'contrasts_pooled.csv', index=False)
    c3.to_csv(P['OUT'] / 'gap_closure.csv', index=False)
    return g, c1, c2, c3
