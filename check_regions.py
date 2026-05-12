import pandas as pd
from pathlib import Path

df = pd.read_csv('coordinate/topological_coordinates.csv', low_memory=False)

def rc(df, b):
    if b in df.columns: return b
    if f'{b}_x' in df.columns: return f'{b}_x'
    if f'{b}_y' in df.columns: return f'{b}_y'
    return None

META_BASES = ['region','session_id','time_idx','timestamp_s','stimulus_id','frame_id','repeat_index']
col_map = {b: rc(df, b) for b in META_BASES}
rename_map = {v: k for k, v in col_map.items() if v and v != k}
df = df.rename(columns=rename_map)

sm = pd.read_csv('allen_cache/stimulus_map.csv')[['stimulus_id','stimulus_name','template_frame']].drop_duplicates('stimulus_id')
df = df.merge(sm, on='stimulus_id', how='left')

print('df columns relevant:', [c for c in df.columns if c in ['stimulus_id','frame_id','template_frame','stimulus_name','region']])
print()

regions = sorted(df['region'].unique())
print(f'Regions ({len(regions)}): {regions}')
print()

for region in regions:
    grp = df[df['region'] == region]
    fid_null = grp['frame_id'].isna().sum()
    tf_null = grp['template_frame'].isna().sum()
    snames = grp['stimulus_name'].dropna().unique().tolist()
    row0 = grp.iloc[0]
    print(f'{region}: rows={len(grp)}, frame_id_null={fid_null}, template_null={tf_null}')
    print(f'  stimulus_names={snames[:3]}')
    print(f'  first row: frame_id={row0.get("frame_id","MISSING")}, template_frame={row0.get("template_frame","MISSING")}, stimulus_id={row0.get("stimulus_id","MISSING")}')
    print()

print('First region:', regions[0] if regions else 'NONE')
