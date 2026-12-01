"""Submits cells as one Slurm job array, optionally inside an Apptainer image."""

import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

from sbb.core.scenario import Cell
from sbb.runner.executors.base import Executor
from sbb.utils.errors import SbbError

# Slurm's default MaxArraySize is 1001, so an array holds at most 1000 tasks.
# ponytail: fixed; read MaxArraySize from `scontrol show config` if a cluster sets it lower.
MAX_ARRAY = 1000


class SlurmExecutor(Executor):
    """Array jobs of at most MAX_ARRAY cells, at most site.max_parallel tasks at a time.

    Each array starts when the one before it ends, so max_parallel holds over all of them.

    site.slurm entries become `#SBATCH --<key>=<value>` lines, and its "extra" entry is copied as
    is, one line per line. With runtime apptainer, each task runs the site's image with
    `apptainer exec --nv` (on CUDA), with the cache and the results directory bound. With runtime
    none, the tasks use the environment sbatch exports, so `sbb` must be on the PATH of the
    submitting shell.
    """

    def submit(self, cells: Sequence[Cell], out_dir: Path) -> list[str]:
        """Write the jobs, submit them with sbatch, and return the arrays' job ids."""
        out_dir.mkdir(parents=True, exist_ok=True)  # apptainer binds only existing paths
        ids: list[str] = []
        for start in range(0, len(cells), MAX_ARRAY):
            chunk = cells[start : start + MAX_ARRAY]
            job = self.write_job(chunk, out_dir)
            script = job / "array.sbatch"
            script.write_text(self.script(job, len(chunk), out_dir.resolve()))
            after = [f"--dependency=afterany:{ids[-1]}"] if ids else []
            command = ["sbatch", "--parsable", *after, str(script)]
            submitted = subprocess.run(command, capture_output=True, text=True, check=False)
            if submitted.returncode:
                raise SbbError(f"sbatch refused {script}: {submitted.stderr.strip()}")
            ids.append(submitted.stdout.strip().split(";")[0])
        return ids

    def script(self, job: Path, n: int, out_dir: Path) -> str:
        """The sbatch script of a job of n cells."""
        options = {k: v for k, v in self.site.slurm.items() if k != "extra"}
        lines = [
            "#!/bin/bash",
            "#SBATCH --job-name=sbb",
            f"#SBATCH --array=0-{n - 1}%{self.site.max_parallel}",
            f"#SBATCH --output={job}/logs/%A_%a.out",
            *(f"#SBATCH --{key}={value}" for key, value in options.items()),
            *self.site.slurm.get("extra", "").splitlines(),
            "set -euo pipefail",
            f"cd {shlex.quote(str(job))}",
        ]
        # The task runs in its job folder, so the cell path holds no quoted part and the shell
        # expands the array index whatever the job path is.
        cell = 'cells/"${SLURM_ARRAY_TASK_ID}".json'
        rest = shlex.join(["--site", "site.yaml", "--out", str(out_dir)])
        return "\n".join([*lines, f"{self.prefix(out_dir)}sbb run-cell {cell} {rest}", ""])

    def prefix(self, out_dir: Path) -> str:
        """The container part of the task command. It binds the cache and out_dir."""
        image = self.site.image
        if self.site.runtime == "none" or image is None:  # SiteProfile: apptainer has an image
            return ""
        gpu = "--nv " if self.site.device == "cuda" else ""
        binds = shlex.quote(f"{self.site.cache_dir},{out_dir}")
        # A container cannot read its own digest. An image pinned by digest passes it on.
        digest = image.partition("@")[2]
        env = f"--env SBB_IMAGE_DIGEST={shlex.quote(digest)} " if digest else ""
        return f"apptainer exec {gpu}{env}--bind {binds} {shlex.quote(image)} "
