"""Strict CSV validation. Missing coordinates are rejected, never silently imputed."""
import csv
import io
from dataclasses import dataclass, field
import numpy as np
from .constants import LABELS, REQUIRED, MAX_BYTES, MAX_ROWS

@dataclass
class Episode:
    policy: str
    episode: str
    command: str
    points: np.ndarray
    reference: np.ndarray | None = None
    observed_action: str | None = None
    group: str | None = None
    split: str | None = None
    task_id: str | None = None
    task_success: int | None = None
    scenario: str | None = None

def parse_csv(text: str) -> list[Episode]:
    try:
        return _parse_csv(text)
    except csv.Error:
        raise ValueError('Malformed CSV or a field exceeding the parser limit.') from None

def _parse_csv(text: str) -> list[Episode]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError('CSV is empty. Upload a UTF-8 CSV with the documented columns.')
    if len(text.encode('utf-8')) > MAX_BYTES:
        raise ValueError('CSV exceeds the 8 MB upload limit.')
    reader = csv.DictReader(io.StringIO(text.lstrip('\ufeff')))
    cols = reader.fieldnames
    if not cols or len(cols) != len(set(cols)) or not set(REQUIRED).issubset(cols):
        raise ValueError('Required unique columns: ' + ', '.join(REQUIRED))
    if ('ref_x' in cols) != ('ref_y' in cols):
        raise ValueError('Reference trajectories require both ref_x and ref_y.')
    groups = {}
    extras = [k for k in ['observed_action','group','split','task_id','task_success','scenario'] if k in cols]
    for row_number, row in enumerate(reader, 2):
        if row_number - 1 > MAX_ROWS:
            raise ValueError('CSV exceeds the 100,000-row limit.')
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f'Row {row_number}: inconsistent number of fields.')
        try:
            policy, episode = row['policy'].strip(), row['episode'].strip()
            command = row['command'].strip().lower()
            step = int(row['step'])
            # No float-to-int coercion: 1.0 and 1e0 are not valid integer steps.
            xy = np.asarray([float(row['x']), float(row['y'])])
            ref = np.asarray([float(row['ref_x']),float(row['ref_y'])]) if 'ref_x' in cols else None
            if not policy or not episode or len(policy)>120 or len(episode)>120 or command not in LABELS or step < 0:
                raise ValueError()
            if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 1e6:
                raise ValueError()
            if ref is not None and (not np.isfinite(ref).all() or np.max(np.abs(ref))>1e6):
                raise ValueError()
            metadata = {k:row[k].strip() for k in extras}
            if 'observed_action' in metadata and metadata['observed_action'] not in LABELS:
                raise ValueError()
            if 'task_success' in metadata and metadata['task_success'] not in ['0','1']:
                raise ValueError()
            if any(not value or len(value)>120 for value in metadata.values()):
                raise ValueError()
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f'Row {row_number}: invalid IDs, command, integer step, optional label, or finite coordinates. Missing values are rejected.') from None
        groups.setdefault((policy,episode), []).append((step,command,xy,ref,metadata))
    if not groups:
        raise ValueError('CSV contains no trajectory rows.')
    episodes=[]
    for (policy, episode), rows in sorted(groups.items()):
        rows.sort(key=lambda r:r[0])
        steps=[r[0] for r in rows]
        if len(rows)<5 or len(rows)>2000 or len(set(steps))!=len(steps) or any(b-a!=1 for a,b in zip(steps,steps[1:])):
            raise ValueError(f'{policy}/{episode}: require 5–2,000 consecutive, unique integer steps.')
        if len({r[1] for r in rows})!=1 or any(r[4]!=rows[0][4] for r in rows):
            raise ValueError(f'{policy}/{episode}: command and episode metadata must remain constant.')
        metadata=rows[0][4].copy()
        if 'task_success' in metadata:
            metadata['task_success']=int(metadata['task_success'])
        episodes.append(Episode(policy,episode,rows[0][1],np.stack([r[2] for r in rows]),
                                np.stack([r[3] for r in rows]) if 'ref_x' in cols else None, **metadata))
    return episodes

def episodes_csv(episodes: list[Episode], training=False, evaluation=False) -> str:
    fields=REQUIRED.copy()
    if training:
        fields += ['observed_action','group','split','scenario']
    if evaluation:
        fields += ['ref_x','ref_y','observed_action','task_id','task_success','scenario']
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=fields)
    writer.writeheader()
    for e in episodes:
        for i,point in enumerate(e.points):
            row=dict(policy=e.policy,episode=e.episode,step=i,command=e.command,x=f'{point[0]:.8f}',y=f'{point[1]:.8f}')
            if training:
                row.update(observed_action=e.observed_action,group=e.group,split=e.split,scenario=e.scenario)
            if evaluation:
                row.update(ref_x=f'{e.reference[i,0]:.8f}',ref_y=f'{e.reference[i,1]:.8f}',observed_action=e.observed_action,
                           task_id=e.task_id,task_success=e.task_success,scenario=e.scenario)
            writer.writerow(row)
    return out.getvalue()

def dataset_summary(episodes):
    return dict(episodes=len(episodes),rows=sum(len(e.points) for e in episodes),policies=len({e.policy for e in episodes}),
                actions={a:sum(e.command==a for e in episodes) for a in LABELS},
                references=sum(e.reference is not None for e in episodes),labels=sum(e.observed_action is not None for e in episodes),
                coordinate_convention='Positive y is up; uniform time steps; synthetic units per step.',
                missing_values='Required missing values rejected; no silent imputation.')
