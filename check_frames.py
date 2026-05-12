import pandas as pd
from pathlib import Path

df = pd.read_csv('coordinate/topological_coordinates.csv', low_memory=False)

def resolve_col(df, base):
    if base in df.columns: return base
    if f'{base}_x' in df.columns: return f'{base}_x'
    if f'{base}_y' in df.columns: return f'{base}_y'
    return None

col_map = {b: resolve_col(df, b) for b in ['stimulus_id', 'frame_id', 'region']}
rename_map = {v: k for k, v in col_map.items() if v and v != k}
df = df.rename(columns=rename_map)

sm = pd.read_csv('allen_cache/stimulus_map.csv')
sm_dedup = sm[['stimulus_id','stimulus_name','template_frame']].drop_duplicates('stimulus_id')
df = df.merge(sm_dedup, on='stimulus_id', how='left')

downloadable = ['natural_movie_one', 'natural_movie_three', 'natural_scenes']
df_dl = df[df['stimulus_name'].isin(downloadable)]

print('=== frame_id vs template_frame per stimulus ===')
for name, grp in df_dl.groupby('stimulus_name'):
    fid = grp['frame_id'].dropna()
    tf  = grp['template_frame'].dropna()
    print(f'{name}:')
    print(f'  frame_id      : min={fid.min()}, max={fid.max()}, nulls={grp["frame_id"].isna().sum()}')
    print(f'  template_frame: min={tf.min()}, max={tf.max()}, nulls={grp["template_frame"].isna().sum()}, -1s={(tf==-1).sum()}')

stim_root = Path('stimulus_frames')
print()
print('=== sample natural_scenes rows ===')
ns = df_dl[df_dl['stimulus_name']=='natural_scenes'][['frame_id','template_frame']].drop_duplicates()
print(ns.sort_values('frame_id').head(20).to_string())
print()

print('=== resolve_stimulus_path simulation ===')
STIMULUS_ROOT = stim_root
missing = []
for _, row in df_dl.sample(min(500, len(df_dl)), random_state=42).iterrows():
    frame_id = int(row.get('frame_id', -1)) if pd.notna(row.get('frame_id', float('nan'))) else -1
    stimulus_name = str(row.get('stimulus_name', '') or '').strip()
    found = False
    if stimulus_name and frame_id >= 0:
        p = STIMULUS_ROOT / stimulus_name / f'frame_{frame_id:06d}.png'
        if p.exists():
            found = True
    if not found:
        missing.append({'stimulus_name': stimulus_name, 'frame_id': frame_id, 'template_frame': row.get('template_frame')})

missing_df = pd.DataFrame(missing)
print(f'Missing: {len(missing_df)} / 500')
if len(missing_df) > 0:
    print(missing_df['stimulus_name'].value_counts().to_string())
    print()
    print('Sample missing rows:')
    print(missing_df.head(20).to_string())
