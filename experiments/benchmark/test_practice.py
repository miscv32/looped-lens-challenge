import json
from unittest.mock import patch

import pytest

from experiments.benchmark import run
from experiments.benchmark.dashboard import comparison


def test_practice_retry_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "TRAINING", tmp_path / "training")
    monkeypatch.setattr("sys.argv", ["benchmark", run.LATE_DEDUP])
    result = dict(score=.6, passed=6, n=10)
    main = dict(score=.2, passed=100, n=500, fixed_e={})
    card = dict(run=dict(experiment=run.LATE_DEDUP, lens="lenses.logit_lens",
                         visits=[47], seconds=1, dataset_sha256="abc", judge_model="local-exact"),
                overall=main, families={})
    with patch.object(run, "evaluate", side_effect=[card, RuntimeError("offline"), result]) as evaluate:
        with pytest.raises(RuntimeError, match="offline"):
            run.main()
        path = tmp_path / run.LATE_DEDUP / "score.json"
        saved = json.loads(path.read_text())
        assert saved["overall"] == main and "practice" not in saved
        run.main()
        run.main()
        assert evaluate.call_count == 3
        assert evaluate.call_args.kwargs["practice"]
        complete = json.loads(path.read_text())
        assert complete["practice"] == result and complete["overall"] == main
        html = comparison([saved, complete])
        assert "practice (separate)" in html and "6/10 passed" in html and "—" in html
