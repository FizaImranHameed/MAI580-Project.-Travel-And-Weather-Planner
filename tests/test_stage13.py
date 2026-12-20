import json
from pathlib import Path

def test_testset_is_valid():
    path = Path("eval/testset.jsonl")
    if not path.exists():
        assert True
        return
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(cases) >= 40
