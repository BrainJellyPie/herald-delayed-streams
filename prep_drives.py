"""Hard-drive streams with naturally delayed labels from the Backblaze Drive Stats records.

One stream per drive model. An instance is the daily reading of the S.M.A.R.T. sensors of one drive. The label is 1 if
the drive fails within the next H days and 0 if it is still working H days later. The label of a failing drive arrives
on the day of the failure, and the label of a working drive arrives after H days.
Readings of drives that leave the records within H days without a failure have no label and are left out.
Stream: PER_DAY readings per day in date order (random order inside a day). Readings before a failure are rare; they are
kept with one constant probability per stream so that they form about POS of the stream.
Input: the daily records of the three drive models as parquet files with the columns date, sn (serial number), model, failure,
and s<k> (raw value of attribute k).
Usage: python prep_drives.py <folder with rows_*.parquet> <out_dir>"""
import sys, glob, numpy as np, pandas as pd, duckdb

SRC, OUT = sys.argv[1], sys.argv[2]
H, PER_DAY, DAYS, POS, MIN_FLEET = 30, 40, 750, 0.10, 1000
FIRST = pd.Timestamp('2014-03-01')                           # from this month on, all sensor attributes are recorded
MODELS = {'ST3000DM001': 'drives_a', 'ST4000DM000': 'drives_b', 'ST12000NM0007': 'drives_c'}
SM = [1, 3, 4, 5, 7, 9, 10, 12, 183, 184, 187, 188, 189, 190, 192, 193, 194, 197, 198, 199, 240, 241, 242]
con = duckdb.connect()
con.execute(f"CREATE VIEW r AS SELECT * FROM read_parquet({sorted(glob.glob(SRC + '/rows_*.parquet'))!r}, union_by_name=true)")
for model, name in MODELS.items():
    con.execute("DROP TABLE IF EXISTS d")
    con.execute(f"""CREATE TABLE d AS SELECT sn, max(date) AS last, min(CASE WHEN failure=1 THEN date END) AS fail
                    FROM r WHERE model='{model}' GROUP BY sn""")
    fleet = con.execute(f"SELECT date, count(*) n FROM r WHERE model='{model}' GROUP BY date ORDER BY date").df()
    fleet['date'] = pd.to_datetime(fleet.date); ok = fleet[(fleet.n >= MIN_FLEET) & (fleet.date >= FIRST)]
    start = pd.Timestamp(ok.date.iloc[0]); end_data = pd.Timestamp(fleet.date.max())
    stop_fleet = pd.Timestamp(ok.date.iloc[-1])                 # last day with enough drives in operation
    end = min(start + pd.Timedelta(days=DAYS - 1), end_data - pd.Timedelta(days=H), stop_fleet)
    cols = ', '.join(f'r.s{k}' for k in SM)
    base = f"""SELECT r.date, r.sn, CASE WHEN d.fail IS NOT NULL AND date_diff('day', r.date, d.fail) BETWEEN 1 AND {H}
                      THEN 1 ELSE 0 END AS y, date_diff('day', r.date, d.fail) AS dtf, {cols}
               FROM r JOIN d USING (sn) WHERE r.model='{model}' AND r.date BETWEEN DATE '{start.date()}' AND DATE '{end.date()}'
                 AND (d.fail IS NULL OR r.date < d.fail)
                 AND (date_diff('day', r.date, d.fail) BETWEEN 1 AND {H} OR d.last >= r.date + {H})"""
    n_days = (end - start).days + 1
    con.execute(f"CREATE OR REPLACE TABLE b AS {base}")
    n_pos, n_neg = con.execute("SELECT sum(y), sum(1-y) FROM b").fetchone()
    n_fail = con.execute(f"SELECT count(*) FROM d WHERE fail BETWEEN DATE '{start.date()}' AND DATE '{(end + pd.Timedelta(days=H)).date()}'").fetchone()[0]
    n_drv = con.execute("SELECT count(DISTINCT sn) FROM b").fetchone()[0]
    pos = con.execute("SELECT * FROM b WHERE y=1 ORDER BY date, sn").df()
    rng = np.random.default_rng(0)
    target = POS * PER_DAY * n_days
    pos = pos[rng.random(len(pos)) < min(1.0, target / len(pos))]
    k0 = int(round(PER_DAY * (1 - POS)))
    con.execute("SELECT setseed(0.5)")
    neg = con.execute(f"""SELECT * EXCLUDE rn FROM (SELECT *, row_number() OVER (PARTITION BY date ORDER BY hash(sn, date, 7)) rn FROM b WHERE y=0)
                          WHERE rn <= {k0} ORDER BY date, sn""").df()
    s = pd.concat([pos, neg], ignore_index=True)
    s['u'] = rng.random(len(s)); s = s.sort_values(['date', 'u'], kind='stable').reset_index(drop=True)
    day = (pd.to_datetime(s.date) - start).dt.days.to_numpy(); y = s.y.to_numpy().astype(int); T = len(s)
    dd = np.where(y == 1, s.dtf.to_numpy(dtype=float), H).astype(int)
    first = np.searchsorted(day, day + dd, side='left')          # first reading of the arrival day
    D = np.where(first < T, np.maximum(first - np.arange(T), 1), 10 ** 8).astype(np.int64)
    feats, X = [], []
    for k in SM:
        v = s[f's{k}'].to_numpy(dtype=float)
        if np.isnan(v).mean() > 0.2 or np.nanstd(v) == 0:
            continue
        v = np.log1p(np.maximum(v, 0)); bad = np.isnan(v)
        for i in np.where(bad)[0]:
            p = v[:i][~bad[:i]]; v[i] = np.median(p[-1000:]) if len(p) else 0.0
        feats.append(k); X.append(v)
    X = np.stack(X, 1)
    M = H * T / n_days
    np.savez_compressed(f'{OUT}/{name}.npz', X=X.astype(np.float32), y=y.astype(np.int32), D=D, delay_days=dd, day=day, M=M,
                        feats=np.array(feats))
    print(f'{model} -> {name}: {start.date()} to {end.date()} ({n_days} days), drives {n_drv}, failures {n_fail}, readings {int(n_pos + n_neg)}, '
          f'before failure {int(n_pos)}; stream T={T}, d={X.shape[1]}, positive {y.mean():.3f}, M={M:.0f}; '
          f'days to failure quartiles {np.percentile(dd[y == 1], [25, 50, 75])}; never arrives {np.mean(D > T):.3f}; attributes {feats}', flush=True)
