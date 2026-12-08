import sys, numpy as np, pandas as pd
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
df = pd.read_csv(sys.argv[1]).replace(-9999, np.nan)
NUM = (['AGE_AT_SCAN','HANDEDNESS_SCORES','FIQ','VIQ','PIQ','AGE_AT_MPRAGE','BMI']
       + [c for c in df.columns if c.startswith('WISC_IV_')]
       + [c for c in df.columns if c.startswith(('anat_','func_'))])
CAT = ['SITE_ID','SEX','HANDEDNESS_CATEGORY','FIQ_TEST_TYPE','VIQ_TEST_TYPE','PIQ_TEST_TYPE',
       'EYE_STATUS_AT_SCAN','qc_rater_1','qc_anat_rater_2','qc_func_rater_2','qc_anat_rater_3','qc_func_rater_3']
y = (df.DX_GROUP == 1).astype(int)
print('shape', df.shape, 'ASD', y.sum(), 'TC', (1-y).sum())
print(len(NUM), len(CAT))
m = df[NUM+CAT].isna()
tab = pd.DataFrame({'miss_all': m.mean(), 'miss_ASD': m[y==1].mean(), 'miss_TC': m[y==0].mean()})
tab['diff'] = tab.miss_ASD - tab.miss_TC
print(tab.round(3).sort_values('diff', key=abs, ascending=False).to_string())
# site-level ASD ratio & missing
s = df.groupby('SITE_ID').agg(n=('DX_GROUP','size'), asd=('DX_GROUP', lambda v: (v==1).mean()))
print(s.round(2).to_string())
# per-site missingness of FIQ/VIQ/PIQ/handedness, by group
for c in ['FIQ','VIQ','PIQ','HANDEDNESS_SCORES','HANDEDNESS_CATEGORY','BMI','EYE_STATUS_AT_SCAN','WISC_IV_VCI']:
    t = df.assign(miss=df[c].isna(), g=y.map({1:'ASD',0:'TC'})).pivot_table(index='SITE_ID', columns='g', values='miss', aggfunc='mean')
    t = t[(t.ASD-t.TC).abs()>0.2]
    if len(t): print('\n', c, 'sites w/ |miss diff|>0.2\n', t.round(2).to_string())
# value distributions
for c in ['FIQ','VIQ','PIQ','AGE_AT_SCAN','BMI','func_mean_fd','func_perc_fd','anat_snr']:
    print(c, 'ASD mean %.2f TC mean %.2f' % (df.loc[y==1,c].mean(), df.loc[y==0,c].mean()))
for c in ['SEX','HANDEDNESS_CATEGORY','EYE_STATUS_AT_SCAN','qc_rater_1','FIQ_TEST_TYPE','VIQ_TEST_TYPE','PIQ_TEST_TYPE','qc_anat_rater_2','qc_func_rater_2']:
    print('\n', pd.crosstab(df[c].fillna('NaN'), y.map({1:'ASD',0:'TC'})).to_string())
