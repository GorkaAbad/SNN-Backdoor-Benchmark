"""Command line interface. The only module that prints."""

import logging
import signal
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Annotated

# SpikingJelly triggers this on import. It must be filtered before the plugin imports below.
warnings.filterwarnings("ignore", message="`torch.jit.script` is deprecated")

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

import sbb.attacks  # noqa: F401  registers the plugins
import sbb.defenses  # noqa: F401
import sbb.metrics  # noqa: F401
from sbb.core.game import Game
from sbb.core.result import CellResult
from sbb.core.scenario import Cell
from sbb.results.bundle import Manifest, check_manifest, make_manifest
from sbb.results.carry import carry, carry_check, unversioned
from sbb.results.policy import VerificationPolicy, unseeded
from sbb.results.replication import REPLICATION_TOLERANCE_PP, ReplicationRecord
from sbb.results.store import LocalResultStore, ResultStore
from sbb.results.table import markdown_table
from sbb.results.validate import validate as validate_files
from sbb.results.verification import LITE_VERIFIER, Verification, matches, verify
from sbb.results.verification import unverified as _unverified
from sbb.runner.executors import executor_for
from sbb.runner.planner import Planner
from sbb.runner.site import SiteProfile
from sbb.runner.spec import BenchmarkSpec, Tolerance
from sbb.site.builder import LeaderboardBuilder
from sbb.site.status import status_rows, summary, write_csv
from sbb.utils.errors import SbbError
from sbb.utils.storage import ArtifactCache, HubStore, LocalStore

app = typer.Typer(no_args_is_help=True, help="SNN backdoor benchmark.")
console = Console()

Site = Annotated[Path | None, typer.Option(help="SiteProfile YAML. Default: local, ~/.cache/sbb.")]
Out = Annotated[Path, typer.Option(help="Results directory.")]
Checks = Annotated[Path, typer.Option(help="Root of the verification records.")]
TrackFilter = Annotated[str | None, typer.Option("--track", help="Only this track.")]
AttackFilter = Annotated[str | None, typer.Option("--attack", help="Only this attack.")]
DefenseFilter = Annotated[str | None, typer.Option("--defense", help="Only this defense.")]


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """Configure logging, and turn SIGTERM into a normal exit."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
        force=True,
    )
    # Slurm sends SIGTERM on scancel and at the time limit. Exiting through SystemExit lets the
    # with blocks remove their staging directories, which can hold gigabytes.
    signal.signal(signal.SIGTERM, _exit_on_signal)


def _exit_on_signal(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def _site(path: Path | None) -> SiteProfile:
    return SiteProfile.load(path) if path else SiteProfile.default()


def _execute(cells: list[Cell], store: ResultStore, site: SiteProfile, out: Path) -> bool:
    """Run or submit the cells without a result, and return whether their results are in.

    A local site with one worker runs them in this process, one with more workers in a pool of
    sbb run-cell processes. A site with a scheduler submits them and returns False.
    """
    pending = Planner.pending(cells, store)
    console.print(f"{len(cells)} cells, {len(pending)} pending")
    if not pending:
        return True
    if site.scheduler == "none" and site.max_parallel == 1:
        game = site.game("in-process")
        for cell in pending:
            _run_cell(game, cell, store)
        return True
    ids = executor_for(site).submit(pending, out)
    if site.scheduler != "none":
        console.print(f"submitted as job {', '.join(ids)}, run this command again when it ends")
        return False
    for cell in pending:
        if result := store.get(cell.key()):
            _print(result)
    return True


def _run_cell(game: Game, cell: Cell, store: ResultStore) -> bool:
    """Run one cell through the Game, save the result, and return False if it failed."""
    console.print(f"[bold]{cell.scenario.name}[/] {cell.attack} × {cell.defense} seed {cell.seed}")
    result = game.run(cell)
    store.save(result)
    _print(result)
    return result.outcome != "failed"


def _print(result: CellResult) -> None:
    metrics = " ".join(f"{k}={v:.4f}" for k, v in result.metrics.items())
    console.print(f"  {result.outcome} {metrics} {result.reason or ''}")


@app.command("run-cell")
def run_cell(cell_json: Path, out: Out = Path("results"), site: Site = None) -> None:
    """Run exactly one cell from its JSON. The entry point every executor calls."""
    cell = Cell.model_validate_json(cell_json.read_text())
    if not _run_cell(_site(site).game("run-cell"), cell, LocalResultStore(out)):
        raise typer.Exit(1)


@app.command()
def run(
    spec: Path,
    track: TrackFilter = None,
    attack: AttackFilter = None,
    defense: DefenseFilter = None,
    site: Site = None,
    out: Out = Path("results"),
) -> None:
    """Plan the cells of SPEC, run or submit the pending ones, and write table.md when done."""
    bench = BenchmarkSpec.load(spec)
    store = LocalResultStore(out)
    cells = Planner(bench).cells(track, attack, defense)
    if not _execute(cells, store, _site(site), out):
        return
    failures = len(Planner.pending(cells, store))
    table = out / bench.version / "table.md"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(markdown_table(store.query(benchmark_version=bench.version)))
    console.print(f"table written to {table}")
    if failures:
        console.print(f"[red]{failures} cells failed[/]")
        raise typer.Exit(1)


@app.command()
def replicate(
    method: str,
    records: Annotated[Path, typer.Option(help="Directory of replication records.")] = Path(
        "replications"
    ),
    site: Site = None,
    out: Out = Path("results"),
    update: Annotated[
        bool, typer.Option(help="Also write the filled record into RECORDS.")
    ] = False,
) -> None:
    """Run the replication record of METHOD and compare our numbers with the paper's.

    The filled record goes to OUT/replications. Use --update only in a local checkout, never in
    a clone that must stay unmodified, such as one on a cluster.
    """
    path = records / f"{method}.yaml"
    record = ReplicationRecord.load(path)
    store = LocalResultStore(out)
    cells = record.cells()
    if not _execute(cells, store, _site(site), out):
        return
    try:  # a seed that failed, or ended invalid_attack, names itself
        filled = record.with_results([store.get(cell.key()) for cell in cells])
    except SbbError as error:
        console.print(f"[red]{error}, the record is not updated[/]")
        raise typer.Exit(1) from None
    table = Table("setting", "metric", "paper %", "ours %")
    for target in filled.targets:
        assert target.ours is not None
        for metric, reported in target.reported.items():
            ours = target.ours[metric]
            row = (f"{reported:.2f}", f"{ours.mean:.2f} ± {ours.std:.2f}")
            table.add_row(target.setting.name, metric, *row)
    console.print(table)
    filled.save(out / "replications" / f"{method}.yaml")
    if update:
        filled.save(path)
    console.print(f"{method}: {filled.status} (tolerance {filled.tolerance_pp} pp)")


zoo = typer.Typer(no_args_is_help=True, help="Share cached models through a Hugging Face Hub repo.")
app.add_typer(zoo, name="zoo")
ZOO = "sbb-zoo/checkpoints"
ZOO_FOLDER = "artifacts"  # the zoo keeps the artifacts of every version as artifacts/<key>/
Repo = Annotated[str, typer.Option(help="Hub repository of the zoo.")]


def _artifact_keys(out: Path, version: str) -> list[str]:
    """The keys of the stored artifacts that the results of version in out reference."""
    results = LocalResultStore(out).query(benchmark_version=version)
    # The poison_set key identifies the poison set, which is rebuilt in every cell, not stored.
    return sorted(
        {key for r in results for name, key in r.artifacts.items() if name != "poison_set"}
    )


@zoo.command("push")
def zoo_push(version: str, repo: Repo = ZOO, out: Out = Path("results"), site: Site = None) -> None:
    """Upload, in one commit, the cached artifacts that the results of VERSION reference.

    Needs a Hub token with write access (HF_TOKEN, or hf auth login).
    """
    local = LocalStore(_site(site).cache_dir / "artifacts")
    keys = _artifact_keys(out, version)
    found = {key: path for key in keys if (path := local.get(key))}
    if found:
        HubStore(repo, prefix=ZOO_FOLDER).put_many(found)
    console.print(f"pushed {len(found)} of {len(keys)} artifacts of {version} to {repo}")


@zoo.command("pull")
def zoo_pull(
    version: str,
    repo: Repo = ZOO,
    revision: Annotated[str, typer.Option(help="Commit or branch of the zoo.")] = "main",
    out: Out = Path("results"),
    site: Site = None,
) -> None:
    """Copy the artifacts that the results of VERSION reference from the Hub into the local cache.

    Runs look up the local cache first. Artifacts missing from the Hub are left out.
    """
    hub = HubStore(repo, revision, prefix=ZOO_FOLDER)
    cache = ArtifactCache(LocalStore(_site(site).cache_dir / "artifacts"), hub)

    def missing(directory: Path) -> None:
        raise SbbError("listed on the Hub but not downloadable")

    keys = _artifact_keys(out, version)
    on_hub = set(hub.keys()).intersection(keys)
    for key in sorted(on_hub):
        cache.get_or_build(key, missing)
    console.print(f"{len(on_hub)} of {len(keys)} artifacts of {version} are in the local cache")


@app.command()
def bundle(
    plugin: Annotated[str, typer.Option(help="The attack or defense whose results to bundle.")],
    out: Out = Path("results"),
    version: Annotated[str | None, typer.Option(help="Only this benchmark version.")] = None,
    models_repo: Annotated[str | None, typer.Option(help="Hub repository of the models.")] = None,
    models_revision: Annotated[str, typer.Option(help="Revision of models_repo.")] = "main",
) -> None:
    """Write the manifest of PLUGIN's results to OUT/manifests/<bundle_id>.json."""
    results = [
        r
        for r in LocalResultStore(out).query()
        if plugin in (r.cell.attack, r.cell.defense)
        and r.cell.track != "replication"
        and version in (None, r.cell.benchmark_version)
    ]
    if not results:
        console.print(f"[red]no results of {plugin} under {out}[/]")
        raise typer.Exit(1)
    manifest = make_manifest(out, results, models_repo, models_revision)
    path = out / "manifests" / f"{manifest.bundle_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n")
    console.print(f"{len(results)} results of {plugin} in {path}")


@app.command()
def validate(paths: list[Path]) -> None:
    """Validate the cards, results, manifests and records in PATHS, as CI does."""
    checked, problems = validate_files(paths)
    for path, found in problems.items():
        for problem in found:
            console.print(f"[red]{path}[/]: {problem}")
    console.print(f"{checked} files checked, {len(problems)} with problems")
    if problems:
        raise typer.Exit(1)


@app.command()
def reproduce(
    result_json: Path,
    verifier: Annotated[str, typer.Option(envvar="SBB_SUBMITTER", help="Your GitHub handle.")],
    verifier_org: Annotated[
        str, typer.Option(envvar="SBB_SUBMITTER_ORG", help="Your organization.")
    ],
    site: Site = None,
    verifications: Annotated[Path, typer.Option(help="Root of the verification records.")] = Path(
        "verifications"
    ),
    tolerance_pp: Annotated[
        float | None, typer.Option(help="Allowed difference. Default: the track's.")
    ] = None,
    benchmarks: Annotated[
        Path, typer.Option(help="Benchmark specs, one of them of the result's version.")
    ] = Path("benchmarks"),
) -> None:
    """Rerun the cell of RESULT_JSON on this site and write a Verification record.

    A rerun that fails where the result did not writes no record and exits 1: a crash here, such
    as a download error or no memory, says nothing about the result.
    """
    original = CellResult.model_validate_json(result_json.read_text())
    # Before the rerun, which can be long. An explicit 0 asks for an exact match.
    tolerance: float | dict[str, float] = (
        _default_tolerance(original, result_json.parent, benchmarks)
        if tolerance_pp is None
        else tolerance_pp
    )
    rerun = _site(site).game("reproduce").run(original.cell)
    if rerun.outcome == "failed" and original.outcome != "failed":
        console.print(f"[red]the rerun failed, no record written[/]: {rerun.reason}")
        raise typer.Exit(1)
    check = verify(original, rerun, verifier, verifier_org)
    path = check.path(verifications, original)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(check.model_dump_json(indent=2) + "\n")
    verdict = "match" if matches(original, check, tolerance) else "mismatch"
    deltas = " ".join(f"{k}={v:+.4f}" for k, v in check.delta.items())
    outcome = "" if check.outcome == original.outcome else f"outcome {check.outcome}"
    console.print(f"{verdict} {deltas} {outcome}".rstrip())
    console.print(f"record written to {path}")


@app.command()
def unverified(
    results: Annotated[Path, typer.Argument(help="Results directory.")] = Path("results"),
    verifications: Checks = Path("verifications"),
    verifier: Annotated[str, typer.Option(help="Whose records count.")] = LITE_VERIFIER,
    track: Annotated[str, typer.Option(help="Only results of this track.")] = "lite",
) -> None:
    """Print the result files of TRACK that no record of VERIFIER covers, one per line.

    The verify-lite workflow reruns them. A result rerun under the same key with other numbers
    needs a new record. A result carried over from another result in RESULTS is left out, since
    sbb carry-over copies the records of its original to it.
    """
    paths = {
        p: CellResult.model_validate_json(p.read_text())
        for p in sorted(results.glob("*/*.json"))
        if p.parent.name != "manifests"
    }
    keys = {r.key for r in paths.values()}
    chosen = [
        r for r in paths.values() if r.cell.track == track and r.provenance.carried_from not in keys
    ]
    pending = {r.key for r in _unverified(chosen, _verifications(verifications), verifier)}
    for path, r in paths.items():
        if r.key in pending:
            console.print(str(path), soft_wrap=True, highlight=False)  # one path per line


@app.command("carry-over")
def carry_over(
    spec: Path,
    source: Annotated[str, typer.Option(help="Benchmark version to carry results from.")],
    results: Annotated[Path, typer.Option(help="Results directory holding SOURCE.")] = Path(
        "results"
    ),
    out: Out = Path("results"),
    verifications: Annotated[
        Path | None, typer.Option(help="Also carry the records under this root.")
    ] = None,
) -> None:
    """Copy the SOURCE results whose cells SPEC plans again unchanged into SPEC's version.

    A cell is unchanged when only its benchmark version differs: same scenario, seed, track and
    attack and defense versions. A larger validity budget (delta_pp) also counts as unchanged
    for ok and not applicable results (sbb.results.carry). Failed results are not carried, and
    cells already in OUT stay. Running it again copies the records that reached the SOURCE
    results since the first carry.
    """
    sources = LocalResultStore(results).query(benchmark_version=source)
    old = {unversioned(r.cell): r for r in sources}
    records: dict[str, list[Verification]] = defaultdict(list)
    if verifications is not None:
        for check in _verifications(verifications / source):
            records[check.result_key].append(check)
    store, carried = LocalResultStore(out), 0
    for cell in Planner(BenchmarkSpec.load(spec)).cells():
        original = old.get(unversioned(cell))
        if original is None:
            continue
        result = store.get(cell.key())
        if result is None:
            result = carry(original, cell)
            if result is None:
                continue
            store.save(result)
            carried += 1
        elif result.provenance.carried_from != original.key:
            continue  # run in this version, so only its own records apply
        if verifications is not None:
            for check in records[original.key]:
                moved = carry_check(check, result)
                path = moved.path(verifications, result)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(moved.model_dump_json(indent=2) + "\n")
    console.print(f"carried {carried} results from {source} into {out}")


@app.command("spot-check")
def spot_check(
    manifest_json: Path,
    k: Annotated[int, typer.Option(help="How many results to pick.")] = 3,
) -> None:
    """Print the full-track results of MANIFEST_JSON that a verifier reruns.

    The choice is seeded by the bundle id, so anyone recomputes it (docs/PLAN.md section 10).
    """
    if problems := check_manifest(manifest_json):
        for problem in problems:
            console.print(f"[red]{manifest_json}[/]: {problem}")
        raise typer.Exit(1)
    manifest = Manifest.model_validate_json(manifest_json.read_text())
    root = manifest_json.parent.parent
    paths = {}
    for entry in manifest.results:
        result = CellResult.model_validate_json((root / entry["path"]).read_text())
        if result.outcome == "ok" and result.cell.track not in ("lite", "replication"):
            paths[result.key] = (result.cell, root / entry["path"])
    cells = [cell for cell, _ in paths.values()]
    picked = VerificationPolicy(Tolerance(), k).sample(cells, int(manifest.bundle_id, 16))
    if not picked:
        console.print("no full-track result ended ok, nothing to spot-check")
    for cell in picked:
        description = f"{cell.scenario.name} {cell.attack} x {cell.defense} seed {cell.seed}"
        console.print(f"sbb reproduce {paths[cell.key()][1]}  # {description}")


def _default_tolerance(original: CellResult, results: Path, benchmarks: Path) -> dict[str, float]:
    """The tolerance of each metric of original, in pp, as the VerificationPolicy judges it.

    It uses the tolerances of the spec of the result's benchmark version, and on the full
    tracks the std over the cell's seeds whose results sit next to it in results. Replications
    have no spec and use the replication tolerance.
    """
    cell = original.cell
    if cell.track == "replication":
        return dict.fromkeys(original.metrics, REPLICATION_TOLERANCE_PP)
    for path in sorted(benchmarks.glob("*.yaml")):
        spec = BenchmarkSpec.load(path)
        if spec.version == cell.benchmark_version:
            siblings = (
                CellResult.model_validate_json(p.read_text()) for p in results.glob("*.json")
            )
            seeds = [
                r for r in siblings if r.outcome == "ok" and unseeded(r.cell) == unseeded(cell)
            ]
            return VerificationPolicy(spec.tolerance).tolerance_pp(original, seeds)
    raise SbbError(f"no benchmark spec of version {cell.benchmark_version} in {benchmarks}")


def _verifications(root: Path) -> list[Verification]:
    return [Verification.model_validate_json(p.read_text()) for p in sorted(root.rglob("*.json"))]


site_app = typer.Typer(no_args_is_help=True, help="The leaderboard site.")
app.add_typer(site_app, name="site")


@site_app.command("build")
def site_build(
    out: Annotated[Path, typer.Option(help="Directory of the site.")] = Path("_site"),
    results: Annotated[Path, typer.Option(help="Results directory.")] = Path("results"),
    replications: Annotated[Path, typer.Option(help="Replication records.")] = Path("replications"),
    verifications: Checks = Path("verifications"),
    benchmarks: Annotated[
        Path, typer.Option(help="Benchmark specs, whose tolerances judge the records.")
    ] = Path("benchmarks"),
) -> None:
    """Build the static, interactive leaderboard into OUT, for GitHub Pages."""
    records = [ReplicationRecord.load(p) for p in sorted(replications.glob("*.yaml"))]
    checks = _verifications(verifications)
    specs = [BenchmarkSpec.load(p) for p in sorted(benchmarks.glob("*.yaml"))]
    tolerances = {spec.version: spec.tolerance for spec in specs}
    builder = LeaderboardBuilder(LocalResultStore(results).query(), records, checks, tolerances)
    builder.build(out)
    console.print(
        f"{len(builder.results)} results, {len(records)} replication records and "
        f"{len(checks)} verifications in {out}/index.html"
    )


@app.command()
def plan(
    spec: Path,
    track: TrackFilter = None,
    attack: AttackFilter = None,
    defense: DefenseFilter = None,
    out: Out = Path("results"),
    csv: Annotated[
        Path | None, typer.Option(help="Write every cell, its state and metrics to this CSV.")
    ] = None,
    verifications: Checks = Path("verifications"),
) -> None:
    """List the cells of SPEC with their status and N/A reasons, or write them to a CSV."""
    benchmark = BenchmarkSpec.load(spec)
    cells = Planner(benchmark).cells(track, attack, defense)
    policy = VerificationPolicy(benchmark.tolerance)
    rows = status_rows(cells, LocalResultStore(out).query(), _verifications(verifications), policy)
    if csv:
        write_csv(rows, csv)
        for name, counts in summary(rows).items():
            states = ", ".join(f"{n} {state}" for state, n in counts.most_common())
            console.print(f"{name}: {sum(counts.values())} cells, {states}")
        console.print(f"written to {csv}")
        return
    table = Table("cell", "track", "scenario", "attack", "defense", "seed", "status")
    for row in rows:
        status = row["state"]
        if status == "not_applicable":
            status = "N/A: " + row["reason"]
        columns = ("track", "scenario", "attack", "defense", "seed")
        table.add_row(row["key"][:12], *(str(row[c]) for c in columns), status)
    console.print(table)


@app.command()
def test(plugin: Annotated[str | None, typer.Option(help="Only this plugin.")] = None) -> None:
    """Run the contract tests, optionally for one plugin."""
    import pytest

    args = ["-q", "tests/contracts"] + (["-k", plugin] if plugin else [])
    raise typer.Exit(pytest.main(args))
