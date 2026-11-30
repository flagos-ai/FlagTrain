# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Exercise the CI selector and workflow matrix on the host."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = Path("tools/ci_checks/select_changed_tests.py")
WORKFLOW = ROOT / ".github/workflows/unittest.yaml"

MATRIX_SCRIPT = """
const { getLabels, matrix, selection, label } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const github = { rest: { issues: {
  listLabelsOnIssue: async () => ({ data: [{ name: label }] }),
} } };
const context = { eventName: 'pull_request', repo: {}, payload: { pull_request: {} } };
const quiet = { log() {} };

async function run() {
  const labels = await new AsyncFunction('github', 'context', 'console', getLabels)(github, context, quiet);
  const env = {
    PR_LABELS: JSON.stringify(labels),
    RUN_GPU: selection.run_gpu,
    TESTS_ONLY: selection.tests_only,
    TEST_TARGETS: selection.test_targets,
    BENCH_TARGETS: selection.bench_targets,
    GENERIC_TARGETS: selection.generic_targets_by_vendor,
  };
  const core = { setOutput: (_, value) => process.stdout.write(value) };
  new Function('require', 'process', 'core', 'console', matrix)(require, { env }, core, quiet);
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


class BackendSelectionTest(unittest.TestCase):
    def test_generic_and_vendor_targets_with_exact_labels(self):
        only_generic = "tests/megatron/test_generic.py"
        specialized = "tests/megatron/test_specialized.py"
        generic_bench = "benchmark/megatron/test_generic_benchmark.py"
        paths = [
            "src/flag_train/megatron/generic.py",
            "src/flag_train/megatron/specialized.py",
            "src/flag_train/runtime/backend/_ascend/megatron/specialized.py",
            only_generic,
            specialized,
            generic_bench,
        ]
        all_targets = f"{only_generic} {specialized}"
        steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["preprocess"]["steps"]
        scripts = {
            step["id"]: step["with"]["script"]
            for step in steps
            if step.get("id") in {"get-labels", "build-backend-matrix"}
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in paths + ["src/flag_train/megatron/__init__.py"]:
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            (root / SELECTOR).parent.mkdir(parents=True)
            shutil.copyfile(ROOT / SELECTOR, root / SELECTOR)
            backends = [
                {
                    "backend": name,
                    "vendor": vendor,
                    "enabled": True,
                    "label_gated": bool(label),
                    "label": label,
                }
                for name, vendor, label in (
                    ("nvidia-cuda133", "nvidia", ""),
                    ("ascend-cann900", "ascend", "vendor/Ascend"),
                    ("metax-maca3810", "metax", "vendor/MetaX"),
                )
            ]
            config = root / ".github/backends.json"
            config.parent.mkdir()
            config.write_text(json.dumps(backends))
            output = root / "selection.txt"
            subprocess.run(
                [sys.executable, SELECTOR, "--changed-files", " ".join(paths)],
                cwd=root,
                env={**os.environ, "GITHUB_OUTPUT": str(output)},
                capture_output=True,
                check=True,
                text=True,
            )
            selection = dict(
                line.split("=", 1) for line in output.read_text().splitlines()
            )

            for label, ascend_targets in (
                ("vendor/Ascend-preview", only_generic),
                ("vendor/Ascend", all_targets),
            ):
                with self.subTest(label=label):
                    result = subprocess.run(
                        ["node", "-e", MATRIX_SCRIPT],
                        cwd=root,
                        input=json.dumps(
                            {
                                "getLabels": scripts["get-labels"],
                                "matrix": scripts["build-backend-matrix"],
                                "selection": selection,
                                "label": label,
                            }
                        ),
                        capture_output=True,
                        check=True,
                        text=True,
                    )
                    entries = json.loads(result.stdout)["include"]
                    by_vendor = {entry["vendor"]: entry for entry in entries}
                    self.assertEqual(len(by_vendor), len(entries))
                    self.assertEqual(
                        by_vendor["ascend"]["test_targets"], ascend_targets
                    )
                    self.assertEqual(
                        by_vendor["ascend"]["bench_targets"], generic_bench
                    )
                    self.assertEqual(by_vendor["metax"]["test_targets"], all_targets)
