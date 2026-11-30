"""Parse every UCBINDEX0204 (FTSE Global Focus USD) daily file into one panel CSV.

Usage: python parse_ucbindex.py <folder with UCBINDEX files> <output.csv.gz>
One row per (date, ISIN). Duplicates for a date: a "v2" file wins over the plain one,
which wins over any other variant (e.g. "-FRBGAMRDS04").
"""
import csv, gzip, os, re, sys
import xlrd, openpyxl

COLS = {  # output name -> header in the file
    'isin': 'ISIN', 'issue': 'Issue', 'coupon': 'Coupon', 'ccy': 'Bond Currency',
    'price': 'Convertible Price', 'eq': 'Equity Price', 'parity': 'Parity', 'delta': 'Delta',
    'cs': 'Credit Spread', 'mcap': 'Market Cap (USDm)', 'w': 'Index Weight', 'region': 'Region',
    'mand': 'Mandatory (Y/N)', 'eqy': 'Equity Yield', 'borrow': 'Stock Borrow',
    'theo': 'Theo. Price', 'ivol': 'Implied Vol.', 'invol': 'Input Vol.',
}

def rank(name):
    return 0 if ' v2' in name else 1 if re.fullmatch(r'UCBINDEX0204-CD_\d{8}\.xlsx?', name) else 2

def rows_of(path):
    if path.endswith('.xlsx'):
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
        return [list(r) for r in ws.iter_rows(values_only=True)]
    ws = xlrd.open_workbook(path).sheet_by_index(0)
    return [ws.row_values(i) for i in range(ws.nrows)]

def main(folder, out):
    by_date = {}
    for f in os.listdir(folder):
        m = re.match(r'UCBINDEX0204-CD_(\d{8}).*\.xlsx?$', f)
        if m:
            by_date.setdefault(m[1], []).append(f)
    n = 0
    with gzip.open(out, 'wt', newline='') as fh:
        w = csv.writer(fh); w.writerow(['date', 'file'] + list(COLS))
        for d in sorted(by_date):
            for f in sorted(by_date[d], key=rank):  # some files are pivot summaries: fall back to the next variant
                rows = rows_of(os.path.join(folder, f))
                hi = next((i for i, r in enumerate(rows) if r and str(r[0]).strip() == 'MACE ID'), None)
                if hi is not None:
                    break
            if hi is None:
                print('skipped (no MACE ID header):', ', '.join(by_date[d]), flush=True); continue
            H = [str(c).strip() for c in rows[hi]]
            ix = {k: H.index(v) if v in H else None for k, v in COLS.items()}
            date = f'{d[:4]}-{d[4:6]}-{d[6:]}'
            for r in rows[hi + 1:]:
                if not r or not isinstance(r[ix['price']], (int, float)) or not r[ix['isin']]:
                    continue
                w.writerow([date, f] + [r[j] if j is not None else '' for j in ix.values()])
            n += 1
            if n % 100 == 0:
                print(n, date, flush=True)
    print('files', n)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
