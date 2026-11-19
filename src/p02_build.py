"""
HMSRE_PERFID4IoT — p02_build.py  (notebook 02: D3 chia client, D4 kiểm tra rò rỉ, D5 đóng băng dữ liệu)

Tạo bộ dữ liệu sẵn sàng cho thí nghiệm từ 02_data/parquet → 02_data/derived/<data-version>/<dataset>/...

Quy ước cột trong dữ liệu derived:
  y_*  : nhãn          (y_A, y_attack_A, y_B, y_attack_B — hoặc y, y_attack với bộ chỉ có một kiểu nhãn)
  k_*  : khoá chia dữ liệu / định danh (client, session, thời gian, thứ tự, MAC, IP, cổng)
  còn lại: đặc trưng mô hình (đã loại cột định danh và chuỗi có số giá trị lớn)
  → Mô hình CHỈ dùng các cột không bắt đầu bằng 'y_' hoặc 'k_'.

Quyết định thiết kế (04/11/2026, TS. Nghiêm duyệt):
  1. Nhãn B (IoT-DIAD) chỉ áp dụng cho Benign + DDoS + DoS + Mirai; nhóm khác y_B = null.
  2. Client = thiết bị IoT (đầu không phải nút tấn công); 9 MAC nút tấn công không làm client.
  3. Ánh xạ IP→MAC cho bộ flow theo từng phiên ghi (ghép file packet/flow theo tên).
  4. File flow gộp nhiều phiên: tách tại khoảng trống > 6 giờ (k_segment).
"""
import os, re, json, time, hashlib, pathlib, datetime
import numpy as np
import pandas as pd
import polars as pl

# ---------------------------------------------------------------- cấu hình
DATA_VERSION = 'data-v1.1'   # v1.1 (04/11/2026): sửa cột ảo, ToN train_test, tên tấn công, cờ k_b_reliable, D4 bền hơn
CANDIDATE_OUI = ['dc:a6:32', 'e4:5f:01']        # nút tấn công IoT-DIAD (kiểm chứng ở cell H, 04/11/2026)
B_SCOPE = ['Benign', 'DDoS', 'DoS', 'Mirai']    # nhóm áp dụng nhãn B
GAP_HOURS = 6                                   # tách phiên khi khoảng trống > 6 giờ
MAX_CAT_CARD = 64                               # chuỗi có ≤ 64 giá trị → giữ làm biến phân loại; nhiều hơn → bỏ
TON_ATTACKER_IPS = [f'192.168.1.{i}' for i in range(30, 40)]   # máy tấn công ToN-IoT (xác nhận ở G1)
MAP_MIN_SHARE, MAP_MIN_ROWS = 0.9, 100          # ngưỡng để ánh xạ MAC/IP → thiết bị
FLOW_B_MIN_RATIO = 0.5   # nhãn B của flow 'tin được' khi tỷ lệ y_B=1 ở flow ≥ 0,5 × tỷ lệ ở packet cùng phiên

ID_COLS = {   # cột định danh: không làm đặc trưng, giữ lại dưới tên k_<tên>
    'iotdiad_packet': ['stream', 'device_mac', 'src_mac', 'dst_mac', 'src_ip', 'dst_ip', 'src_port', 'dst_port',
                       'eth_src_oui', 'eth_dst_oui'],
    'iotdiad_flow':   ['Flow ID', 'Src IP', 'Dst IP', 'Src Port', 'Dst Port', 'Timestamp', 'Label'],
    'ton_iot':        ['ts', 'src_ip', 'dst_ip', 'src_port', 'dst_port'],
    'edge':           ['frame.time', 'ip.src_host', 'ip.dst_host', 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4',
                       'http.file_data', 'http.request.full_uri', 'icmp.transmit_timestamp', 'http.request.uri.query',
                       'tcp.options', 'tcp.payload', 'tcp.srcport', 'tcp.dstport', 'udp.port', 'mqtt.msg'],
    'nf_v3':          [],   # xác định theo tên cột (ADDR, L4_*_PORT, FLOW_START/END)
    'nbaiot':         [],
}
KEEP_AS_KEY = {   # cột định danh nào giữ lại làm khoá (k_*) — phần còn lại bỏ hẳn
    'iotdiad_packet': ['device_mac', 'src_mac', 'dst_mac', 'src_ip', 'dst_ip', 'src_port', 'dst_port'],
    'iotdiad_flow':   ['Src IP', 'Dst IP', 'Src Port', 'Dst Port', 'Timestamp'],
    'ton_iot':        ['ts', 'src_ip', 'dst_ip', 'src_port', 'dst_port'],
    'edge':           ['frame.time', 'ip.src_host', 'ip.dst_host'],
}

P = {}   # đường dẫn, khởi tạo bằng init()

def init(base):
    P['BASE'] = base
    P['PQ'] = pathlib.Path(f'{base}/02_data/parquet')
    P['OUT'] = pathlib.Path(f'{base}/02_data/derived/{DATA_VERSION}')
    P['META'] = P['OUT'] / '_meta'
    P['REPORTS'] = pathlib.Path(f'{base}/02_data/reports')
    P['META'].mkdir(parents=True, exist_ok=True)
    P['LOG'] = P['META'] / 'build_log.txt'
    return P

def say(msg):
    line = f'{datetime.datetime.now().strftime("%H:%M:%S")}  {msg}'
    print(line, flush=True)
    with open(P['LOG'], 'a') as fh:
        fh.write(line + '\n')

def norm_name(s):
    """Chuẩn hoá tên lớp/tấn công: 'DDoS ACK Fragmentation' ~ 'DDoS-ACK_Fragmentation' → 'ddos-ack-fragmentation'."""
    return re.sub(r'[\s_\-]+', '-', str(s)).strip('-').lower()

def cand_expr(col):
    return pl.col(col).cast(pl.Utf8).str.to_lowercase().str.slice(0, 8).is_in(CANDIDATE_OUI)

def key_name(c):
    return 'k_' + re.sub(r'[^0-9a-zA-Z]+', '_', c).strip('_').lower()

# ---------------------------------------------------------------- kế hoạch đặc trưng (thống nhất schema giữa các file)
HEX_RE = r'^0[xX][0-9a-fA-F]+$'

def feature_plan(files, drop_cols, label_cols, sample_rows=50_000, max_files=40):
    """Quyết định kiểu từng cột từ mẫu nhiều file: numeric | hex | cat | drop."""
    drop = set(drop_cols) | set(label_cols)
    step = max(1, len(files) // max_files)
    samples = []
    for f in files[::step]:
        df = pl.scan_parquet(f).head(sample_rows).collect()
        if df.height:
            samples.append(df.select([pl.col(c).cast(pl.Utf8) for c in df.columns]))
    if not samples:
        return {}
    s = pl.concat(samples, how='diagonal')
    plan = {}
    for c in s.columns:
        if c in drop:
            continue
        v = s[c].drop_nulls()
        v = v.filter(~v.is_in(['', '-', 'nan', 'NaN', 'None']))
        if v.len() == 0:
            plan[c] = 'drop_empty'; continue
        num_ok = v.cast(pl.Float64, strict=False).drop_nulls().len() / v.len()
        hex_ok = v.str.contains(HEX_RE).sum() / v.len()
        if num_ok >= 0.99:
            plan[c] = 'numeric'
        elif num_ok + hex_ok >= 0.99:
            plan[c] = 'hex'
        elif v.n_unique() <= MAX_CAT_CARD:
            plan[c] = 'cat'
        else:
            plan[c] = 'drop_highcard'
    return plan

def apply_plan(lf, plan, names):
    exprs = []
    for c, kind in plan.items():
        if kind not in ('numeric', 'hex', 'cat'):
            continue
        if c not in names:
            exprs.append(pl.lit(None, dtype=pl.Utf8 if kind == 'cat' else pl.Float64).alias(c)); continue
        if kind == 'numeric':
            exprs.append(pl.col(c).cast(pl.Utf8).cast(pl.Float64, strict=False).alias(c))
        elif kind == 'hex':
            x = pl.col(c).cast(pl.Utf8)
            exprs.append(pl.when(x.str.contains(HEX_RE))
                           .then(x.str.slice(2).str.to_integer(base=16, strict=False).cast(pl.Float64))
                           .otherwise(x.cast(pl.Float64, strict=False)).alias(c))
        elif kind == 'cat':
            exprs.append(pl.col(c).cast(pl.Utf8).alias(c))
    return exprs

def key_exprs(names, cols):
    return [pl.col(c).cast(pl.Utf8).alias(key_name(c)) for c in cols if c in names]

def write(df, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.tmp')
    df.write_parquet(tmp, compression='zstd')
    tmp.rename(out)

def save_json(obj, name):
    with open(P['META'] / name, 'w') as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)

def load_json(name):
    p = P['META'] / name
    return json.load(open(p)) if p.exists() else None

# ================================================================ IoT-DIAD
def iotdiad_dirs():
    root = P['PQ'] / 'iot-diad-2024'
    return (root / 'Device Identification_Anomaly Detection - Packet Based Features',
            root / 'Anomaly Detection - Flow Based features')

def iotdiad_meta(rel):
    parts = pathlib.Path(rel).parts
    cat = 'Benign' if parts[0].lower().startswith('benign') else parts[0]
    stem = pathlib.Path(parts[-1]).stem.replace('.pcap_Flow', '')
    attack = 'benign' if cat == 'Benign' else norm_name(parts[-2] if len(parts) > 2 else re.sub(r'\d+$', '', stem))
    return cat, attack, stem

def build_mac2dev(pk_files):
    """MAC (không phải nút tấn công) → device_mac: từ các gói thiết bị tự gửi."""
    parts = []
    for f in pk_files:
        parts.append(pl.scan_parquet(f)
                       .select(pl.col('src_mac').cast(pl.Utf8).str.to_lowercase().alias('mac'),
                               pl.col('device_mac').cast(pl.Utf8).alias('dev'))
                       .filter(~cand_expr('mac') & ~cand_expr('dev') & pl.col('mac').is_not_null())
                       .group_by(['mac', 'dev']).len().collect())
    d = pl.concat(parts).group_by(['mac', 'dev']).agg(pl.col('len').sum())
    tot = d.group_by('mac').agg(pl.col('len').sum().alias('tot'))
    top = (d.sort('len', descending=True).group_by('mac', maintain_order=True).first()
             .join(tot, on='mac').with_columns((pl.col('len') / pl.col('tot')).alias('share')))
    ok = top.filter((pl.col('share') >= MAP_MIN_SHARE) & (pl.col('tot') >= MAP_MIN_ROWS))
    return ok.select(['mac', 'dev']), top

def build_iotdiad_packet(force=False):
    PK, _ = iotdiad_dirs()
    files = sorted(PK.rglob('*.parquet'))
    say(f'IoT-DIAD packet: {len(files)} file')
    plan = load_json('plan_iotdiad_packet.json')
    if plan is None or force:
        plan = feature_plan(files, ID_COLS['iotdiad_packet'], [])
        save_json(plan, 'plan_iotdiad_packet.json')
    say(f'  kế hoạch đặc trưng: {sum(v in ("numeric","hex","cat") for v in plan.values())} giữ / '
        f'{sum(v.startswith("drop") for v in plan.values())} bỏ')
    mpath = P['META'] / 'iotdiad_mac2dev.parquet'
    if mpath.exists() and not force:
        mac2dev = pl.read_parquet(mpath)
    else:
        mac2dev, top = build_mac2dev(files)
        mac2dev.write_parquet(mpath); top.write_csv(P['META'] / 'iotdiad_mac2dev_all.csv')
    say(f'  ánh xạ MAC→thiết bị: {mac2dev.height} MAC')
    stats = []
    for k, f in enumerate(files, 1):
        rel = str(f.relative_to(PK))
        out = P['OUT'] / 'iotdiad_packet' / rel
        if out.exists() and not force:
            continue
        cat, attack, stem = iotdiad_meta(rel)
        lf = pl.scan_parquet(f)
        names = lf.collect_schema().names()
        df = (lf.with_row_index('k_order')
                .with_columns(pl.col('device_mac').cast(pl.Utf8).alias('_dev'),
                              pl.col('src_mac').cast(pl.Utf8).str.to_lowercase().alias('_src'),
                              pl.col('dst_mac').cast(pl.Utf8).str.to_lowercase().alias('_dst'))
                .join(mac2dev.lazy().rename({'mac': '_dst', 'dev': '_dst_dev'}), on='_dst', how='left')
                .with_columns((cand_expr('_src') | cand_expr('_dst')).alias('k_attacker_involved'),
                              cand_expr('_dev').alias('_dev_is_cand'))
                .with_columns(pl.when(~pl.col('_dev_is_cand')).then(pl.col('_dev'))
                                .when(~cand_expr('_dst')).then(pl.col('_dst_dev'))
                                .otherwise(None).fill_null('unassigned').alias('k_client'))
                .with_columns(pl.lit(cat).alias('k_category'), pl.lit(stem).alias('k_session'),
                              pl.lit(int(cat != 'Benign')).cast(pl.Int8).alias('y_A'), pl.lit(attack).alias('y_attack_A'))
                .with_columns(
                    (pl.lit(0) if cat == 'Benign' else
                     pl.col('k_attacker_involved').cast(pl.Int8) if cat in B_SCOPE else
                     pl.lit(None, dtype=pl.Int8)).cast(pl.Int8).alias('y_B'))
                .with_columns(pl.when(pl.col('y_B') == 1).then(pl.lit(attack))
                                .when(pl.col('y_B') == 0).then(pl.lit('benign'))
                                .otherwise(None).alias('y_attack_B'))
                .select(apply_plan(None, plan, names) +
                        key_exprs(names, KEEP_AS_KEY['iotdiad_packet']) +
                        ['k_order', 'k_client', 'k_category', 'k_session', 'k_attacker_involved',
                         'y_A', 'y_attack_A', 'y_B', 'y_attack_B'])
                .collect())
        write(df, out)
        r = df.select(pl.len().alias('rows'), pl.col('y_B').sum().alias('yB1'),
                      (pl.col('y_B') == 0).sum().alias('yB0'), pl.col('y_B').null_count().alias('yBnull'),
                      (pl.col('k_client') == 'unassigned').sum().alias('unassigned'),
                      pl.col('k_client').n_unique().alias('clients')).row(0, named=True)
        stats.append({'file': rel, 'category': cat, 'attack': attack, **r})
        if k % 20 == 0:
            say(f'  [{k}/{len(files)}] {rel}')
    if stats:
        _append_csv(pd.DataFrame(stats), P['META'] / 'stats_iotdiad_packet.csv')
    say('IoT-DIAD packet: xong')

def session_maps(pk_file, mac2dev):
    """Trong một phiên: IP của nút tấn công; IP → thiết bị (học từ cả chiều gửi và chiều nhận)."""
    d = pl.scan_parquet(pk_file).select(
        pl.col('src_mac').cast(pl.Utf8).str.to_lowercase().alias('smac'),
        pl.col('dst_mac').cast(pl.Utf8).str.to_lowercase().alias('dmac'),
        pl.col('src_ip').cast(pl.Utf8).alias('sip'), pl.col('dst_ip').cast(pl.Utf8).alias('dip'),
        pl.col('device_mac').cast(pl.Utf8).alias('dev')).collect()
    internal = lambda c: pl.col(c).str.starts_with('192.168.')
    cand_ips = set(d.filter(cand_expr('smac') & internal('sip'))['sip'].unique().to_list()) | \
               set(d.filter(cand_expr('dmac') & internal('dip'))['dip'].unique().to_list())
    non_ips = set(d.filter(~cand_expr('smac') & internal('sip'))['sip'].unique().to_list())
    ambiguous = cand_ips & non_ips
    cand_ips -= ambiguous
    by_src = (d.filter(~cand_expr('smac') & ~cand_expr('dev') & internal('sip'))
                .group_by(['sip', 'dev']).len().rename({'sip': 'ip'}))
    by_dst = (d.filter(~cand_expr('dmac') & internal('dip'))
                .join(mac2dev.rename({'mac': 'dmac', 'dev': 'ddev'}), on='dmac', how='inner')
                .group_by(['dip', 'ddev']).len().rename({'dip': 'ip', 'ddev': 'dev'}))
    g = pl.concat([by_src, by_dst]).group_by(['ip', 'dev']).agg(pl.col('len').sum())
    tot = g.group_by('ip').agg(pl.col('len').sum().alias('tot'))
    top = (g.sort('len', descending=True).group_by('ip', maintain_order=True).first().join(tot, on='ip')
             .filter((pl.col('len') / pl.col('tot') >= MAP_MIN_SHARE) & (pl.col('tot') >= 10))
             .filter(~pl.col('ip').is_in(list(cand_ips))))
    return sorted(cand_ips), sorted(ambiguous), top.select(['ip', 'dev'])

def segment_ids(epoch, gap_s):
    """Tách phiên theo khoảng trống: trả về mã đoạn cho từng dòng."""
    t = np.asarray(epoch, dtype='float64')
    seg = np.zeros(len(t), dtype='int32')
    ok = ~np.isnan(t)
    if ok.sum() < 2:
        return seg
    order = np.argsort(t[ok])
    ts = t[ok][order]
    br = np.concatenate([[0], np.cumsum(np.diff(ts) > gap_s)])
    tmp = np.empty(ok.sum(), dtype='int32'); tmp[order] = br
    seg[ok] = tmp; seg[~ok] = -1
    return seg

def build_iotdiad_flow(force=False):
    PK, FL = iotdiad_dirs()
    mpath = P['META'] / 'iotdiad_mac2dev.parquet'
    if not mpath.exists():
        raise RuntimeError('Chạy build_iotdiad_packet() trước (cần iotdiad_mac2dev.parquet)')
    mac2dev = pl.read_parquet(mpath)
    pk_by_stem = {}
    for f in PK.rglob('*.parquet'):
        pk_by_stem.setdefault(f.stem, []).append(f)
    files = [f for f in sorted(FL.rglob('*.parquet')) if 'Timestamp' in pl.scan_parquet(f).collect_schema().names()]
    skipped = [str(f.relative_to(FL)) for f in FL.rglob('*.parquet')
               if 'Timestamp' not in pl.scan_parquet(f).collect_schema().names()]
    say(f'IoT-DIAD flow: {len(files)} file dùng được | bỏ {len(skipped)} (không header): {skipped}')
    plan = load_json('plan_iotdiad_flow.json')
    if plan is None or force:
        plan = feature_plan(files, ID_COLS['iotdiad_flow'], [])
        save_json(plan, 'plan_iotdiad_flow.json')
    stats, sess_info = [], []
    for k, f in enumerate(files, 1):
        rel = str(f.relative_to(FL))
        out = P['OUT'] / 'iotdiad_flow' / rel
        if out.exists() and not force:
            continue
        cat, attack, stem = iotdiad_meta(rel)
        pk = pk_by_stem.get(stem, [])
        matched = len(pk) == 1
        if matched:
            cand_ips, amb, ip2dev = session_maps(pk[0], mac2dev)
        else:
            cand_ips, amb, ip2dev = [], [], pl.DataFrame({'ip': [], 'dev': []}, schema={'ip': pl.Utf8, 'dev': pl.Utf8})
        sess_info.append({'flow_file': rel, 'packet_match': str(pk[0].relative_to(PK)) if matched else
                          ('nhiều' if pk else 'không có'), 'cand_ips': len(cand_ips), 'ambiguous_ips': len(amb),
                          'ip2dev': ip2dev.height})
        lf = pl.scan_parquet(f)
        names = lf.collect_schema().names()
        base = (lf.with_row_index('k_order')
                  .with_columns(pl.col('Src IP').cast(pl.Utf8).alias('_s'), pl.col('Dst IP').cast(pl.Utf8).alias('_d'),
                                pl.col('Timestamp').cast(pl.Utf8)
                                  .str.strptime(pl.Datetime, '%d/%m/%Y %I:%M:%S %p', strict=False).alias('k_time'))
                  .with_columns(pl.col('_s').is_in(cand_ips).alias('_sc'), pl.col('_d').is_in(cand_ips).alias('_dc'))
                  .with_columns((pl.col('_sc') | pl.col('_dc')).alias('k_attacker_involved'),
                                pl.when(pl.col('_sc')).then(pl.col('_d'))
                                  .when(pl.col('_s').str.starts_with('192.168.')).then(pl.col('_s'))
                                  .otherwise(pl.col('_d')).alias('_ep'))
                  .join(ip2dev.lazy().rename({'ip': '_ep', 'dev': 'k_client'}), on='_ep', how='left')
                  .with_columns(pl.col('k_client').fill_null('unassigned')))
        if cat == 'Benign':
            yb = pl.lit(0)
        elif cat in B_SCOPE and matched:
            yb = pl.col('k_attacker_involved').cast(pl.Int8)
        else:
            yb = pl.lit(None, dtype=pl.Int8)
        df = (base.with_columns(pl.lit(cat).alias('k_category'), pl.lit(stem).alias('k_session'),
                                pl.lit(int(cat != 'Benign')).cast(pl.Int8).alias('y_A'), pl.lit(attack).alias('y_attack_A'),
                                yb.cast(pl.Int8).alias('y_B'))
                  .with_columns(pl.when(pl.col('y_B') == 1).then(pl.lit(attack))
                                  .when(pl.col('y_B') == 0).then(pl.lit('benign')).otherwise(None).alias('y_attack_B'))
                  .select(apply_plan(None, plan, names) + key_exprs(names, [c for c in KEEP_AS_KEY['iotdiad_flow'] if c != 'Timestamp']) +
                          ['k_order', 'k_time', 'k_client', 'k_category', 'k_session', 'k_attacker_involved',
                           'y_A', 'y_attack_A', 'y_B', 'y_attack_B'])
                  .collect())
        ep = df['k_time'].dt.epoch('s').to_numpy()
        df = df.with_columns(pl.Series('k_segment', segment_ids(ep, GAP_HOURS * 3600)))
        # cờ tin cậy nhãn B: so tỷ lệ y_B=1 của flow với packet cùng phiên (packet gán theo MAC nên chắc hơn;
        # flow gán theo IP nên hỏng khi IP nguồn bị giả mạo, ví dụ ICMP fragmentation, SYN flood)
        pk_share = None
        if matched:
            pk_out = P['OUT'] / 'iotdiad_packet' / pk[0].relative_to(PK)
            if pk_out.exists():
                pk_share = pl.scan_parquet(pk_out).select(pl.col('y_B').mean()).collect().item()
        fl_share = df['y_B'].mean() if df['y_B'].null_count() < df.height else None
        reliable = (cat == 'Benign') or (pk_share is not None and fl_share is not None and pk_share > 0
                                         and fl_share >= FLOW_B_MIN_RATIO * pk_share)
        df = df.with_columns(pl.lit(bool(reliable)).alias('k_b_reliable'))
        write(df, out)
        r = df.select(pl.len().alias('rows'), pl.col('y_B').sum().alias('yB1'), (pl.col('y_B') == 0).sum().alias('yB0'),
                      pl.col('y_B').null_count().alias('yBnull'), (pl.col('k_client') == 'unassigned').sum().alias('unassigned'),
                      pl.col('k_segment').n_unique().alias('segments')).row(0, named=True)
        stats.append({'file': rel, 'category': cat, 'attack': attack, 'packet_matched': matched, **r,
                      'pk_yB1_share': None if pk_share is None else round(pk_share, 4),
                      'fl_yB1_share': None if fl_share is None else round(fl_share, 4), 'b_reliable': bool(reliable)})
        if k % 20 == 0:
            say(f'  [{k}/{len(files)}] {rel}')
    if stats:
        _append_csv(pd.DataFrame(stats), P['META'] / 'stats_iotdiad_flow.csv')
        _append_csv(pd.DataFrame(sess_info), P['META'] / 'iotdiad_flow_session_maps.csv')
    say('IoT-DIAD flow: xong')

# ================================================================ ToN-IoT
def build_ton_iot(force=False):
    src = P['PQ'] / 'ton-iot'
    proc = sorted((src / 'Processed_Network_dataset').glob('*.parquet'))
    tt = sorted(src.rglob('train_test_network.parquet'))
    plan = load_json('plan_ton_iot.json')
    if plan is None or force:
        plan = feature_plan(proc + tt, ID_COLS['ton_iot'], ['label', 'type'])
        save_json(plan, 'plan_ton_iot.json')
    say(f'ToN-IoT: {len(proc)} file processed + {len(tt)} train_test')
    stats = []
    for f in proc + tt:
        sub = 'train_test' if f in tt else 'processed'
        out = P['OUT'] / 'ton_iot' / sub / f.name
        if out.exists() and not force:
            continue
        lf = pl.scan_parquet(f)
        names = lf.collect_schema().names()
        df = (lf.with_row_index('k_order')
                .with_columns(pl.col('src_ip').cast(pl.Utf8).alias('_s'), pl.col('dst_ip').cast(pl.Utf8).alias('_d'))
                .with_columns(pl.col('_s').is_in(TON_ATTACKER_IPS).alias('_sa'), pl.col('_d').is_in(TON_ATTACKER_IPS).alias('_da'))
                .with_columns((pl.col('_sa') | pl.col('_da')).alias('k_attacker_involved'),
                              pl.when(pl.col('_sa')).then(pl.col('_d')).otherwise(pl.col('_s')).alias('k_client'),
                              (pl.col('ts').cast(pl.Utf8).cast(pl.Float64, strict=False) if 'ts' in names
                               else pl.lit(None, dtype=pl.Float64)).alias('k_time_epoch'),
                              pl.col('label').cast(pl.Utf8).cast(pl.Int8, strict=False).alias('y'),
                              pl.col('type').cast(pl.Utf8).str.to_lowercase().alias('y_attack'),
                              pl.lit(f.stem).alias('k_session'))
                .select(apply_plan(None, plan, names) + key_exprs(names, [c for c in KEEP_AS_KEY['ton_iot'] if c != 'ts']) +
                        ['k_order', 'k_time_epoch', 'k_client', 'k_session', 'k_attacker_involved', 'y', 'y_attack'])
                .collect())
        write(df, out)
        stats.append({'file': f'{sub}/{f.name}', 'rows': df.height, 'y1': int(df['y'].sum()),
                      'attacker_involved': int(df['k_attacker_involved'].sum())})
    if stats:
        _append_csv(pd.DataFrame(stats), P['META'] / 'stats_ton_iot.csv')
    say('ToN-IoT: xong')

# ================================================================ N-BaIoT
def build_nbaiot(force=False):
    src = P['PQ'] / 'nbaiot'
    files = [f for f in sorted(src.rglob('*.parquet')) if len(f.relative_to(src).parts) >= 2]
    plan = load_json('plan_nbaiot.json')
    if plan is None or force:
        plan = feature_plan(files, [], [])
        save_json(plan, 'plan_nbaiot.json')
    say(f'N-BaIoT: {len(files)} file')
    for f in files:
        parts = f.relative_to(src).parts
        out = P['OUT'] / 'nbaiot' / f.relative_to(src)
        if out.exists() and not force:
            continue
        dev = parts[0]
        if len(parts) == 2:
            y, att = 0, 'benign'
        else:
            y, att = 1, norm_name(parts[1].replace('_attacks', '') + '-' + pathlib.Path(parts[-1]).stem)
        lf = pl.scan_parquet(f)
        names = lf.collect_schema().names()
        df = (lf.with_row_index('k_order')
                .with_columns(pl.lit(dev).alias('k_client'), pl.lit(f'{dev}/{att}').alias('k_session'),
                              pl.lit(y).cast(pl.Int8).alias('y'), pl.lit(att).alias('y_attack'))
                .select(apply_plan(None, plan, names) + ['k_order', 'k_client', 'k_session', 'y', 'y_attack'])
                .collect())
        write(df, out)
    say('N-BaIoT: xong')

# ================================================================ Edge-IIoTset (bộ "Selected dataset for ML and DL")
def build_edge(force=False):
    src = P['PQ'] / 'edge-iiotset'
    files = [f for f in sorted(src.rglob('*.parquet')) if 'Selected dataset' in str(f)]
    plan = load_json('plan_edge.json')
    if plan is None or force:
        plan = feature_plan(files, ID_COLS['edge'], ['Attack_label', 'Attack_type'])
        save_json(plan, 'plan_edge.json')
    say(f'Edge-IIoTset: {len(files)} file (Selected dataset)')
    for f in files:
        out = P['OUT'] / 'edge' / f.name
        if out.exists() and not force:
            continue
        lf = pl.scan_parquet(f)
        names = lf.collect_schema().names()
        df = (lf.with_row_index('k_order')
                .with_columns(pl.col('Attack_label').cast(pl.Utf8).cast(pl.Float64, strict=False).cast(pl.Int8).alias('y'),
                              pl.col('Attack_type').cast(pl.Utf8).str.replace_all(r'[\s_\-]+', '-').str.strip_chars('-').str.to_lowercase().alias('y_attack'),
                              pl.lit(f.stem).alias('k_session'))
                .select(apply_plan(None, plan, names) + key_exprs(names, KEEP_AS_KEY['edge']) +
                        ['k_order', 'k_session', 'y', 'y_attack'])
                .collect())
        write(df, out)
    say('Edge-IIoTset: xong')

# ================================================================ NF-v3
def build_nf_v3(force=False):
    src = P['PQ'] / 'nf-v3'
    files = [f for f in sorted(src.rglob('*.parquet')) if 'Features' not in f.name]
    say(f'NF-v3: {len(files)} file')
    for f in files:
        name = f.stem.lower()
        out = P['OUT'] / 'nf_v3' / f'{name}.parquet'
        if out.exists() and not force:
            continue
        lf = pl.scan_parquet(f)
        names = lf.collect_schema().names()
        ids = [c for c in names if 'ADDR' in c.upper() or c.upper() in ('L4_SRC_PORT', 'L4_DST_PORT')
               or c.upper().startswith(('FLOW_START', 'FLOW_END'))]
        plan = load_json(f'plan_{name}.json')
        if plan is None or force:
            plan = feature_plan([f], ids, ['Label', 'Attack'], sample_rows=200_000, max_files=1)
            save_json(plan, f'plan_{name}.json')
        tcol = next((c for c in names if c.upper().startswith('FLOW_START')), None)
        src_ip = next((c for c in names if 'SRC_ADDR' in c.upper()), None)
        dst_ip = next((c for c in names if 'DST_ADDR' in c.upper()), None)
        df = (lf.with_row_index('k_order')
                .with_columns(pl.col('Label').cast(pl.Utf8).cast(pl.Int8, strict=False).alias('y'),
                              pl.col('Attack').cast(pl.Utf8).str.to_lowercase().alias('y_attack'),
                              pl.lit(name).alias('k_session'),
                              (pl.col(tcol).cast(pl.Float64, strict=False) if tcol else pl.lit(None, dtype=pl.Float64)).alias('k_time_ms'))
                .select(apply_plan(None, plan, names) + key_exprs(names, [c for c in ids if c != tcol]) +
                        ['k_order', 'k_time_ms', 'k_session', 'y', 'y_attack']))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + '.tmp')
        df.sink_parquet(tmp, compression='zstd')          # ghi theo luồng, không nạp cả file vào RAM
        tmp.rename(out)
        say(f'  {name}: {pl.scan_parquet(out).select(pl.len()).collect().item():,} dòng')
    say('NF-v3: xong')

# ================================================================ D3 — khả thi chia client
def client_report():
    rows = []
    for ds, ycol, rel in [('iotdiad_packet', 'y_B', False), ('iotdiad_flow', 'y_B', False), ('iotdiad_flow', 'y_B', True),
                          ('ton_iot/processed', 'y', False), ('nbaiot', 'y', False)]:
        d = P['OUT'] / ds
        files = sorted(d.rglob('*.parquet'))
        if not files:
            continue
        lf = pl.concat([(pl.scan_parquet(f).filter(pl.col('k_b_reliable')) if rel else pl.scan_parquet(f))
                        .select(['k_client', ycol]) for f in files], how='vertical_relaxed')
        ds_tag = ds + ('|reliable' if rel else '')
        g = (lf.filter(pl.col(ycol).is_not_null() & (pl.col('k_client') != 'unassigned'))
               .group_by('k_client').agg(pl.len().alias('rows'), (pl.col(ycol) == 1).sum().alias('pos'),
                                         (pl.col(ycol) == 0).sum().alias('neg')).collect())
        g.write_csv(P['META'] / f'clients_{ds_tag.replace("/", "_").replace("|", "_")}.csv')
        for thr in [1_000, 10_000]:
            both = g.filter((pl.col('pos') >= thr) & (pl.col('neg') >= thr))
            rows.append({'dataset': ds_tag, 'label': ycol, 'clients_total': g.height, 'threshold': thr,
                         'clients_both_classes': both.height,
                         'rows_in_those_clients': int(both['rows'].sum()) if both.height else 0})
    rep = pd.DataFrame(rows)
    rep.to_csv(P['META'] / 'D3_client_feasibility.csv', index=False)
    return rep

# ================================================================ D4 — kiểm tra rò rỉ
def leakage_audit(sample=300_000, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    targets = [('iotdiad_packet', 'y_A'), ('iotdiad_packet', 'y_B'), ('iotdiad_flow', 'y_A'), ('iotdiad_flow', 'y_B'),
               ('ton_iot/processed', 'y'), ('edge', 'y'), ('nf_v3', 'y'), ('nbaiot', 'y')]
    targets.insert(4, ('iotdiad_flow', 'y_B|reliable'))
    LABEL_KEYS = ('k_src_mac', 'k_dst_mac', 'k_device_mac', 'k_src_ip', 'k_dst_ip')   # khoá dùng để ĐỊNH NGHĨA nhãn B
    TIME_KEYS = ('k_time', 'k_time_epoch', 'k_time_ms')
    out = []
    for ds, ytag in targets:
      try:
        ycol, only_rel = ytag.split('|')[0], ytag.endswith('|reliable')
        files = sorted((P['OUT'] / ds).rglob('*.parquet'))
        if not files:
            continue
        schemas = [pl.scan_parquet(f).collect_schema() for f in files]
        common = set(schemas[0].names()).intersection(*[set(x.names()) for x in schemas[1:]])
        names0 = [c for c in schemas[0].names() if c in common]
        feats = [c for c in names0 if not c.startswith(('k_', 'y_')) and c not in ('y', 'y_attack')]
        keys = [c for c in names0 if c.startswith('k_') and c not in ('k_order', 'k_session', 'k_category',
                                                                    'k_attacker_involved', 'k_segment', 'k_b_reliable')]
        bad = [c for c in feats if any(c.lower() == x.lower() for v in ID_COLS.values() for x in v)]
        per = max(1, sample // len(files))
        parts = []
        for f in files:
            lf = pl.scan_parquet(f).filter(pl.col(ycol).is_not_null())
            if only_rel:
                lf = lf.filter(pl.col('k_b_reliable'))
            n = lf.select(pl.len()).collect().item()
            if n:
                parts.append(lf.select(keys + feats + [ycol]).gather_every(max(1, n // per)).collect())
        d = pl.concat(parts, how='diagonal_relaxed')
        if d[ycol].n_unique() < 2:
            out.append({'dataset': ds, 'label': ycol, 'note': 'chỉ 1 lớp trong mẫu'}); continue
        y = d[ycol].to_numpy().astype(int)
        def enc(cols):
            X = d.select([pl.col(c).cast(pl.Utf8).cast(pl.Categorical).to_physical().cast(pl.Float64)
                          if d.schema[c] in (pl.Utf8, pl.String, pl.Categorical, pl.Boolean)
                          else pl.col(c).cast(pl.Float64, strict=False) for c in cols]).to_numpy()
            return X
        res = {'dataset': ds, 'label': ytag, 'rows': len(y), 'pos_rate': round(y.mean(), 4),
               'n_features': len(feats), 'n_files_schema_diff': sum(len(x) != len(schemas[0]) for x in schemas),
               'id_cols_in_features': ', '.join(bad) or '—'}
        for name, cols in [('auc_keys_only', [c for c in keys if c not in TIME_KEYS]),
                           ('auc_keys_nonlabel', [c for c in keys if c not in TIME_KEYS + LABEL_KEYS]),
                           ('auc_time_only', [c for c in keys if c in TIME_KEYS])]:
            if not cols:
                res[name] = None; continue
            if 'k_time' in cols:
                X = d.select(pl.col('k_time').dt.epoch('s').cast(pl.Float64)).to_numpy()
            else:
                X = enc(cols)
            clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
            res[name] = round(float(np.mean(cross_val_score(clf, X, y, cv=3, scoring='roc_auc'))), 4)
        fd = d.select(feats)
        res['dup_feature_rows_share'] = round(1 - fd.unique().height / fd.height, 4)
        out.append(res)
        say(f'  D4 {ds}/{ytag}: {res}')
      except Exception as e:
        out.append({'dataset': ds, 'label': ytag, 'note': f'LỖI: {e}'[:300]})
        say(f'  ❌ D4 {ds}/{ytag}: {e}')
    rep = pd.DataFrame(out)
    rep.to_csv(P['META'] / 'D4_leakage_audit.csv', index=False)
    return rep

# ================================================================ D5 — đóng băng
def freeze(hash_files=True):
    rows = []
    for f in sorted(P['OUT'].rglob('*.parquet')):
        if '_meta' in f.parts:
            continue
        sch = pl.scan_parquet(f).collect_schema()
        r = {'file': str(f.relative_to(P['OUT'])), 'bytes': f.stat().st_size,
             'rows': pl.scan_parquet(f).select(pl.len()).collect().item(),
             'n_cols': len(sch), 'schema_sha1': hashlib.sha1(json.dumps({k: str(v) for k, v in sch.items()}).encode()).hexdigest()[:12]}
        if hash_files:
            h = hashlib.sha256()
            with open(f, 'rb') as fh:
                for chunk in iter(lambda: fh.read(64 << 20), b''):
                    h.update(chunk)
            r['sha256'] = h.hexdigest()
        rows.append(r)
    man = pd.DataFrame(rows)
    man.to_csv(P['META'] / 'MANIFEST.csv', index=False)
    cfg = {'data_version': DATA_VERSION, 'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
           'candidate_oui': CANDIDATE_OUI, 'b_scope': B_SCOPE, 'gap_hours': GAP_HOURS, 'max_cat_card': MAX_CAT_CARD,
           'ton_attacker_ips': TON_ATTACKER_IPS, 'map_min_share': MAP_MIN_SHARE, 'map_min_rows': MAP_MIN_ROWS,
           'flow_b_min_ratio': FLOW_B_MIN_RATIO, 'id_cols': ID_COLS, 'files': len(man), 'rows_total': int(man['rows'].sum()),
           'manifest_sha256': hashlib.sha256(man.to_csv(index=False).encode()).hexdigest()}
    save_json(cfg, 'VERSION.json')
    return man, cfg

def _append_csv(df, path):
    df.to_csv(path, mode='a', index=False, header=not os.path.exists(path))
