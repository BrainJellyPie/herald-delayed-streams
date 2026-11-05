"""Lending Club real event-time labels (36-month loans issued 2007-06 .. 2015-12).

Label: 1 = Charged Off / Default, 0 = Fully Paid (including the 'Does not meet the credit policy' variants).
Revelation month: Fully Paid -> last payment month; Charged Off -> last payment month + 5 (charge-off after ~150 days
past due; issue month + 5 when no payment was made). Delay (months) = revelation month - issue month (>= 1).
Only origination-time features are used (no payment-history columns).
Stream: issue-month order, random order inside a month (seed 0), at most CAP loans per month (uniform sample), so that
instance time is roughly proportional to calendar time. The delay in instances is the number of stream instances
issued between the issue month and the revelation month (labels revealed after the last issue month never arrive).
Usage: python prep_lendingclub.py <csv> <out_npz>"""
import sys, numpy as np, pandas as pd

CSV, OUT = sys.argv[1], sys.argv[2]
CAP = 500
num = ['loan_amnt', 'int_rate', 'installment', 'annual_inc', 'dti', 'delinq_2yrs', 'fico_range_low',
       'inq_last_6mths', 'open_acc', 'pub_rec', 'revol_bal', 'revol_util', 'total_acc', 'pub_rec_bankruptcies']
cat = ['sub_grade', 'emp_length', 'home_ownership', 'verification_status', 'purpose']
cols = num + cat + ['term', 'issue_d', 'loan_status', 'last_pymnt_d', 'earliest_cr_line']
parts = []
for ch in pd.read_csv(CSV, usecols=cols, chunksize=200000, low_memory=False):
    ch = ch[ch['term'].astype(str).str.strip() == '36 months']
    parts.append(ch)
df = pd.concat(parts, ignore_index=True)
st = df['loan_status'].astype(str)
lab = np.where(st.str.contains('Charged Off') | (st == 'Default'), 1, np.where(st.str.contains('Fully Paid'), 0, -1))
df['label'] = lab
df['issue'] = pd.to_datetime(df['issue_d'], format='%b-%Y', errors='coerce')
df['lastp'] = pd.to_datetime(df['last_pymnt_d'], format='%b-%Y', errors='coerce')
df['ecl'] = pd.to_datetime(df['earliest_cr_line'], format='%b-%Y', errors='coerce')
df = df[(df['issue'] >= '2007-06-01') & (df['issue'] <= '2015-12-01')]
n_all = len(df)
n_unres = int((df['label'] < 0).sum())
df = df[df['label'] >= 0].copy()
mi = (df['issue'].dt.year * 12 + df['issue'].dt.month).astype(int)
ml = (df['lastp'].dt.year * 12 + df['lastp'].dt.month)
rev = np.where(df['label'] == 1, np.where(ml.notna(), ml + 5, mi + 5), np.where(ml.notna(), ml, mi + 36))
df['mi'] = mi.values; df['mrev'] = np.maximum(rev.astype(int), mi.values + 1)
rng = np.random.default_rng(0)
keep = []
for m, g in df.groupby('mi'):
    idx = g.index.values
    if len(idx) > CAP:
        idx = rng.choice(idx, CAP, replace=False)
    keep.append(rng.permutation(idx))
order = np.concatenate(keep)
d = df.loc[order].reset_index(drop=True)


def fill_past_median(v):
    """Replace a missing value by the median of the observed values of the earlier loans in the stream order,
    or by zero when no earlier loan has an observed value."""
    v = np.asarray(v, dtype=float).copy()
    obs = ~np.isnan(v)
    for i in np.where(~obs)[0]:
        past = v[:i][obs[:i]]
        v[i] = np.median(past) if past.size else 0.0
    return v


# missing values: median of the earlier loans of the stream (past data only)
X = [fill_past_median(d[c].astype(float).values) for c in num]
chl = (d['issue'] - d['ecl']).dt.days / 365.25                                  # credit history length (years)
X.append(fill_past_median(chl.values))
for c in cat:
    codes = pd.Categorical(d[c].astype(str)).codes.astype(float)
    X.append(codes)
X = np.stack(X, 1)
X[:, num.index('annual_inc')] = np.log1p(X[:, num.index('annual_inc')])
X[:, num.index('revol_bal')] = np.log1p(X[:, num.index('revol_bal')])
y = d['label'].values.astype(np.int32)
# delay in instance units: first stream index whose issue month >= revelation month
mi_s = d['mi'].values; mr_s = d['mrev'].values
first_of_month = {}
for i, m in enumerate(mi_s):
    first_of_month.setdefault(m, i)
months = np.array(sorted(first_of_month)); starts = np.array([first_of_month[m] for m in months])
T = len(y)
pos = np.searchsorted(months, mr_s, side='left')
arr_idx = np.where(pos < len(months), starts[np.minimum(pos, len(months) - 1)], T + 10 ** 7)
D = np.maximum(arr_idx - np.arange(T), 1).astype(np.int64)
dm = (mr_s - mi_s).astype(np.int64)
inst_per_month = T / len(months)
np.savez_compressed(OUT, X=X.astype(np.float32), y=y, D=D, delay_months=dm, issue_month=mi_s,
                    inst_per_month=inst_per_month)
print(f'all 36m loans in range {n_all}, unresolved dropped {n_unres}, stream T={T}, months={len(months)}, '
      f'inst/month={inst_per_month:.0f}, default rate={y.mean():.3f}')
for k in (0, 1):
    q = np.percentile(dm[y == k], [10, 25, 50, 75, 90])
    print(f'class {k}: delay months p10/25/50/75/90 = {q}, never within stream: {(arr_idx[y == k] > T).mean():.3f}')
print('features', X.shape[1])
