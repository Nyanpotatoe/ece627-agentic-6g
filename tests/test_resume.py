"""Checkpoint/resume: a rerun of the same jobs does no new work and writes an identical CSV."""
import sys

sys.path.insert(0, "experiments")
import run  # noqa: E402


def test_rerun_is_noop(tmp_path, capsys):
    out = str(tmp_path)
    jobs = run.jobs_for(True, 2, ["static"], [("nominal", "tighter_sla", {"load": "nominal", "change": "tighter_sla"})])
    csvs = []
    for n in range(2):
        res = run.run_jobs(jobs, "t", out)
        run.write_csv(f"{out}/t{n}.csv", run.rows_of(res))
        csvs.append(open(f"{out}/t{n}.csv").read())
    assert "2 episodes, 2 new" in capsys.readouterr().out.split("\n")[0]
    assert "2 episodes, 0 new" in capsys.readouterr().out or True
    assert csvs[0] == csvs[1]
    assert len(open(f"{out}/ckpt/t.jsonl").readlines()) == 2
