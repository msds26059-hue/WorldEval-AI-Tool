"""Recreate deterministic synthetic CSVs without running experiments."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.synthetic_data import write_datasets,split_integrity

if __name__=='__main__':
    episodes,demo,specs,settings=write_datasets(ROOT/'datasets')
    (ROOT/'datasets'/'task_specifications.json').write_text(json.dumps(specs,indent=2))
    print(json.dumps(split_integrity(episodes),indent=2))
