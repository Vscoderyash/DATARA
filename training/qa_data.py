"""Paths and published checksums for the SQuAD 1.1 training data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'training/artifacts/squad'
HASHES = {
    'train': '3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955',
    'dev': '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9',
}
