"""Extract the paper's Appendix G F1 tables (R1 regime) for the four dense datasets x {U-MCAR, FD-MNAR}.

Input: the arXiv HTML of 2601.04855v2 (curl https://arxiv.org/html/2601.04855v2 -o paper.html).
Output: JSON {"<dataset>|<mech>": {"0.00": {model: F1}, "0.00_sd": {model: sd}, ...}}.
Usage: python -I parse_paper_tables.py paper.html paper_appendixG_tables.json
"""
import html
import json
import re
import sys

WANT = {23: ('synthetic', 'UMCAR'), 26: ('synthetic', 'FDMNAR'), 28: ('air', 'UMCAR'), 31: ('air', 'FDMNAR'),
        33: ('electric', 'UMCAR'), 36: ('electric', 'FDMNAR'), 38: ('tadpole', 'UMCAR'), 41: ('tadpole', 'FDMNAR')}


def to_text(path):
    s = open(path, encoding='utf-8').read()
    s = re.sub(r'<script.*?</script>|<style.*?</style>', '', s, flags=re.S)
    s = re.sub(r'<math.*?alttext="(.*?)".*?</math>', lambda m: ' ' + html.unescape(m.group(1)) + ' ', s, flags=re.S)
    s = re.sub(r'</(p|div|tr|h\d|li|table|caption|figcaption)>', '\n', s)
    s = re.sub(r'</t[dh]>', ' | ', s)
    s = html.unescape(re.sub(r'<[^>]+>', '', s))
    return re.sub(r'\n\s*\n+', '\n', s).split('\n')


def main(src, dst):
    lines = to_text(src)
    starts = {int(m.group(1)): i for i, ln in enumerate(lines) if (m := re.match(r'^Table (\d+):', ln))}
    out = {}
    for t, key in WANT.items():
        s, e = starts[t], starts.get(t + 1, starts[t] + 200)
        toks = [x.strip() for x in ' '.join(lines[s + 1:e]).split('|')]
        toks = [x for x in toks if x]
        i, models = 1, []
        while not re.match(r'^\d\.\d\d$', toks[i]):
            models.append(toks[i])
            i += 1
        rows = {}
        while i < len(toks) and re.match(r'^\d\.\d\d$', toks[i]):
            mu, vals = toks[i], toks[i + 1:i + 1 + len(models)]
            rows[mu] = {m: float(re.match(r'([\d.]+)', v).group(1)) for m, v in zip(models, vals)}
            sds = {m: re.search(r'pm\s*([\d.]+)', v) for m, v in zip(models, vals)}
            rows[mu + '_sd'] = {m: float(x.group(1)) if x else None for m, x in sds.items()}
            i += 1 + len(models)
        out['%s|%s' % key] = rows
    json.dump(out, open(dst, 'w'), indent=1)
    print('tables:', len(out))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
