import json
from pathlib import Path

import pytest
import yaml
from click import unstyle
from typer.testing import CliRunner

from sbb.cli import app
from sbb.core.result import CellResult
from sbb.results.carry import unversioned
from sbb.results.replication import ReplicationRecord
from sbb.results.store import LocalResultStore
from sbb.runner.planner import Planner
from sbb.runner.spec import BenchmarkSpec
from tests.conftest import SCENARIO
from tests.unit.test_site import _check

ROOT = Path(__file__).parents[2]
SMOKE = ROOT / "benchmarks" / "smoke.yaml"


def _site(tmp_path: Path) -> Path:
    site = tmp_path / "site.yaml"
    site.write_text(f"name: test\ndevice: cpu\ncache_dir: {tmp_path / 'cache'}\n")
    return site


def test_smoke_run_writes_results_and_table(tmp_path: Path) -> None:
    out, site = tmp_path / "results", _site(tmp_path)
    result = CliRunner().invoke(app, ["run", str(SMOKE), "--site", str(site), "--out", str(out)])
    assert result.exit_code == 0, result.output
    version_dir = out / "smoke-0.1.0"
    assert len(list(version_dir.glob("*.json"))) == 4
    table = (version_dir / "table.md").read_text()
    assert "static_patch" in table and "fine_tuning" in table

    again = CliRunner().invoke(app, ["run", str(SMOKE), "--site", str(site), "--out", str(out)])
    assert "4 cells, 0 pending" in unstyle(again.output)

    planned = CliRunner().invoke(app, ["plan", str(SMOKE), "--out", str(out)])
    assert planned.exit_code == 0 and unstyle(planned.output).count(" ok ") == 4


def test_carry_over_copies_identical_cells_and_their_records(tmp_path: Path) -> None:
    out, site, checks = tmp_path / "results", _site(tmp_path), tmp_path / "verifications"
    ran = CliRunner().invoke(app, ["run", str(SMOKE), "--site", str(site), "--out", str(out)])
    assert ran.exit_code == 0, ran.output
    old = next((out / "smoke-0.1.0").glob("*.json"))
    original = CellResult.model_validate_json(old.read_text())
    record = _check(original, "match")
    path = record.path(checks, original)
    path.parent.mkdir(parents=True)
    path.write_text(record.model_dump_json())
    spec = yaml.safe_load(SMOKE.read_text()) | {"version": "smoke-0.2.0"}
    new_spec = tmp_path / "smoke2.yaml"
    new_spec.write_text(yaml.safe_dump(spec))

    args = ["carry-over", str(new_spec), "--source", "smoke-0.1.0", "--results", str(out)]
    carried = CliRunner().invoke(app, [*args, "--out", str(out), "--verifications", str(checks)])
    assert carried.exit_code == 0, carried.output
    assert len(list((out / "smoke-0.2.0").glob("*.json"))) == 4
    assert len(list((checks / "smoke-0.2.0").glob("*/*.json"))) == 1
    again = CliRunner().invoke(app, ["run", str(new_spec), "--site", str(site), "--out", str(out)])
    assert "4 cells, 0 pending" in unstyle(again.output)  # nothing left to run
    # verify-lite reruns only the 3 unverified originals, whose records carry-over copies.
    unverified = ["unverified", str(out), "--verifications", str(checks)]
    listed = unstyle(CliRunner().invoke(app, unverified).output).split()
    assert len(listed) == 3 and all("smoke-0.1.0" in path for path in listed)

    # A record of the original that lands after the carry follows it on the next carry-over.
    late = _check(original, "match", "another-verifier")
    late.path(checks, original).write_text(late.model_dump_json())
    synced = CliRunner().invoke(app, [*args, "--out", str(out), "--verifications", str(checks)])
    assert synced.exit_code == 0, synced.output
    assert "carried 0 results" in unstyle(synced.output)
    assert len(list((checks / "smoke-0.2.0").glob("*/*.json"))) == 2


def test_benchmark_1_0_1_reruns_only_the_attacks_rejected_at_3_pp(tmp_path: Path) -> None:
    spec, stored, out = ROOT / "benchmarks" / "v1.0.1.yaml", ROOT / "results", tmp_path / "results"
    args = ["carry-over", str(spec), "--source", "1.0.0", "--results", str(stored)]
    carried = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert carried.exit_code == 0, carried.output
    assert "carried 1740 results" in unstyle(carried.output)  # 1695 ok, 45 not applicable
    sources = LocalResultStore(stored).query(benchmark_version="1.0.0")
    old = {unversioned(r.cell): r for r in sources}
    pending = Planner.pending(Planner(BenchmarkSpec.load(spec)).cells(), LocalResultStore(out))
    assert len(pending) == 105
    assert {old[unversioned(cell)].outcome for cell in pending} == {"invalid_attack"}


def test_run_cell_runs_one_cell_from_json(tmp_path: Path) -> None:
    cell = Planner(BenchmarkSpec.load(SMOKE)).cells(attack="no_attack", defense="no_defense")[0]
    cell_json = tmp_path / "cell.json"
    cell_json.write_text(cell.model_dump_json())
    out = tmp_path / "results"
    args = ["run-cell", str(cell_json), "--site", str(_site(tmp_path)), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    saved = json.loads((out / "smoke-0.1.0" / f"{cell.key()}.json").read_text())
    assert saved["outcome"] == "ok" and saved["provenance"]["executor"] == "run-cell"


def test_replicate_runs_the_record_and_fills_it(tmp_path: Path) -> None:
    records, out = tmp_path / "replications", tmp_path / "results"
    records.mkdir()
    budget = SCENARIO.budget.model_copy(update={"delta_pp": 100.0})
    setting = SCENARIO.model_copy(update={"budget": budget}).model_dump(mode="json")
    record = {
        "method": "static_patch",
        "source": "test",
        "seeds": [0],
        "targets": [{"setting": setting, "reported": {"ca": 100.0, "asr_all": 100.0}}],
    }
    (records / "static_patch.yaml").write_text(yaml.safe_dump(record))
    args = ["replicate", "static_patch", "--records", str(records), "--site", str(_site(tmp_path))]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    filled = ReplicationRecord.load(out / "replications" / "static_patch.yaml")
    assert filled.status == "replicated" and filled.targets[0].ours is not None
    assert ReplicationRecord.load(records / "static_patch.yaml").status == "pending"

    again = CliRunner().invoke(app, [*args, "--out", str(out), "--update"])
    assert "1 cells, 0 pending" in unstyle(again.output)
    assert ReplicationRecord.load(records / "static_patch.yaml").status == "replicated"


def test_run_with_a_process_pool(tmp_path: Path) -> None:
    # max_parallel 2 runs each cell in its own sbb run-cell process.
    site = tmp_path / "site.yaml"
    site.write_text(f"name: pool\ndevice: cpu\nmax_parallel: 2\ncache_dir: {tmp_path / 'cache'}\n")
    out = tmp_path / "results"
    args = ["run", str(SMOKE), "--attack", "no_attack", "--site", str(site), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert len(list((out / "smoke-0.1.0").glob("*.json"))) == 2
    assert "no_attack" in (out / "smoke-0.1.0" / "table.md").read_text()


def test_spot_check_picks_full_results_from_the_bundle_id(tmp_path: Path) -> None:
    out, site = tmp_path / "results", _site(tmp_path)
    spec = yaml.safe_load(SMOKE.read_text())
    spec["tracks"] = {"full": spec["tracks"]["lite"]}  # spot checks are for the full track
    full = tmp_path / "full.yaml"
    full.write_text(yaml.safe_dump(spec))
    ran = CliRunner().invoke(app, ["run", str(full), "--site", str(site), "--out", str(out)])
    assert ran.exit_code == 0, ran.output
    bundled = CliRunner().invoke(app, ["bundle", "--plugin", "static_patch", "--out", str(out)])
    assert bundled.exit_code == 0, bundled.output
    (manifest,) = (out / "manifests").iterdir()
    picked = [CliRunner().invoke(app, ["spot-check", str(manifest), "--k", "1"]) for _ in range(2)]
    assert picked[0].exit_code == 0, picked[0].output
    lines = [line for line in unstyle(picked[0].output).splitlines() if "sbb reproduce" in line]
    assert len(lines) == 1 and picked[0].output == picked[1].output


def test_bundle_validate_and_reproduce_a_plugin(tmp_path: Path) -> None:
    out, site = tmp_path / "results", _site(tmp_path)
    assert (
        CliRunner()
        .invoke(app, ["run", str(SMOKE), "--site", str(site), "--out", str(out)])
        .exit_code
        == 0
    )
    bundled = CliRunner().invoke(app, ["bundle", "--plugin", "static_patch", "--out", str(out)])
    assert bundled.exit_code == 0, bundled.output
    (manifest,) = (out / "manifests").iterdir()
    content = json.loads(manifest.read_text())
    assert len(content["results"]) == 2 and content["plugins"]["static_patch"] == "1.0.0"
    assert manifest.stem == content["bundle_id"]

    valid = CliRunner().invoke(
        app, ["validate", str(out), str(SMOKE.parent.parent / "replications")]
    )
    assert valid.exit_code == 0, valid.output

    original = next((out / "smoke-0.1.0").glob("*.json"))
    verifications = tmp_path / "verifications"
    args = ["reproduce", str(original), "--site", str(site), "--verifications", str(verifications)]
    args += ["--benchmarks", str(SMOKE.parent), "--verifier", "bob", "--verifier-org", "lab"]
    reproduced = CliRunner().invoke(app, args)
    assert reproduced.exit_code == 0, reproduced.output
    (record,) = verifications.rglob("*.json")
    assert unstyle(reproduced.output).startswith("match")  # same seed, same CPU: exact
    assert CliRunner().invoke(app, ["validate", str(record)]).exit_code == 0
    # verify-lite reruns the lite results that no record of its verifier covers.
    pending = ["unverified", str(out), "--verifications", str(verifications)]
    listed = CliRunner().invoke(app, [*pending, "--verifier", "bob"])
    assert listed.exit_code == 0 and str(original) not in listed.output
    others = sorted(p for p in (out / "smoke-0.1.0").glob("*.json") if p != original)
    assert unstyle(listed.output).split() == [str(p) for p in others]

    # An explicit tolerance of 0 is exact: a result half a point off no longer matches.
    shifted = json.loads(original.read_text())
    shifted["metrics"]["ca"] -= 0.005
    copy = tmp_path / "shifted" / original.name
    copy.parent.mkdir()
    copy.write_text(json.dumps(shifted))
    strict = [*args[:1], str(copy), *args[2:], "--tolerance-pp", "0"]
    exact = CliRunner().invoke(app, strict)
    assert exact.exit_code == 0 and unstyle(exact.output).startswith("mismatch")

    # By default the spec's tolerance applies: smoke allows 1 pp on lite, the default 3 pp.
    shifted["metrics"]["ca"] -= 0.015
    copy.write_text(json.dumps(shifted))
    by_spec = tmp_path / "by_spec"
    loose = ["reproduce", str(copy), "--site", str(site), "--verifications", str(by_spec)]
    loose += ["--verifier", "bob", "--verifier-org", "lab"]
    judged = CliRunner().invoke(app, [*loose, "--benchmarks", str(SMOKE.parent)])
    assert judged.exit_code == 0 and unstyle(judged.output).startswith("mismatch")

    # A card with broken YAML is reported, not a crash.
    broken = tmp_path / "cards" / "broken.yaml"
    broken.parent.mkdir()
    broken.write_text("name: [unclosed\n")
    checked = CliRunner().invoke(app, ["validate", str(broken)])
    assert checked.exit_code == 1 and "broken.yaml" in unstyle(checked.output)

    # A result changed after bundling no longer matches the manifest.
    key = content["results"][0]["path"]
    tampered = json.loads((out / key).read_text())
    tampered["metrics"]["asr"] = 0.5
    (out / key).write_text(json.dumps(tampered))
    invalid = CliRunner().invoke(app, ["validate", str(manifest)])
    assert invalid.exit_code == 1 and "sha256" in unstyle(invalid.output)


def test_reproduce_judges_full_results_with_the_seed_tolerance(tmp_path: Path) -> None:
    from sbb.cli import _default_tolerance
    from tests.unit.test_policy import _result

    seeds = [_result(0, ca=0.90), _result(1, ca=0.92), _result(2, ca=0.94)]  # std 1.63 pp
    for r in [*seeds, _result(0, track="lite", ca=0.5)]:  # another cell, left out of the std
        (tmp_path / f"{r.key}.json").write_text(r.model_dump_json())
    tolerance = _default_tolerance(seeds[0], tmp_path, SMOKE.parent)
    assert tolerance == {"ca": pytest.approx(2.0 * 1.63299, abs=1e-4)}  # max(2 pp, 2 x std)
    lite = _result(track="lite", ca=0.5)
    assert _default_tolerance(lite, tmp_path, SMOKE.parent) == {"ca": 1.0}


def test_reproduce_writes_no_record_when_the_rerun_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_policy import _result

    original = _result(track="lite", ca=0.9)
    path = tmp_path / f"{original.key}.json"
    path.write_text(original.model_dump_json())
    failed = {"outcome": "failed", "reason": "no dataset", "metrics": {}}
    crashed = original.model_copy(update=failed)
    monkeypatch.setattr("sbb.core.game.Game.run", lambda self, cell: crashed)
    records = tmp_path / "verifications"
    args = ["reproduce", str(path), "--site", str(_site(tmp_path)), "--tolerance-pp", "1"]
    args += ["--verifications", str(records)]
    who = {"SBB_SUBMITTER": "bob", "SBB_SUBMITTER_ORG": "lab"}
    result = CliRunner().invoke(app, args, env=who)
    assert result.exit_code == 1 and "no dataset" in unstyle(result.output)
    assert not records.exists()  # a crash of the rerun would otherwise dispute the result
    # A record must name its verifier, or the policy could not tell whose it is.
    anonymous = CliRunner().invoke(app, args, env=dict.fromkeys(who))
    assert anonymous.exit_code == 2 and not records.exists()


def test_replicate_names_a_seed_that_did_not_end_ok(tmp_path: Path) -> None:
    from tests.unit.test_policy import PROVENANCE

    records, out = tmp_path / "replications", tmp_path / "results"
    records.mkdir()
    setting = SCENARIO.model_dump(mode="json")
    record = {
        "method": "static_patch",
        "source": "test",
        "seeds": [0],
        "targets": [{"setting": setting, "reported": {"asr_all": 100.0}}],
    }
    (records / "static_patch.yaml").write_text(yaml.safe_dump(record))
    (cell,) = ReplicationRecord.load(records / "static_patch.yaml").cells()
    reason = "the attack costs 9 pp of clean accuracy"
    stored = CellResult(
        key=cell.key(), cell=cell, outcome="invalid_attack", reason=reason, provenance=PROVENANCE
    )
    LocalResultStore(out).save(stored)
    args = ["replicate", "static_patch", "--records", str(records), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and reason in unstyle(result.output)
    assert not (out / "replications").exists()
