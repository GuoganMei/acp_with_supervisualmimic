"""Test cache isolation and the no-install path without a cluster."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import runpy

launch = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/dlc/launch.py"))
kernel_paths = launch["kernel_paths"]


class StartupTests(unittest.TestCase):
    def test_cache_scope(self):
        args = ["/shared", "env1", "NVIDIA GeForce RTX 4090", (8, 9), "2.9.0+cu128", "12.8"]
        key = kernel_paths(*args)
        self.assertEqual(key, kernel_paths(*args))
        for i, value in enumerate(["/other", "env2", "A100", (8, 0), "2.10", "13.0"]):
            variant = args.copy()
            variant[i] = value
            other = kernel_paths(*variant)
            self.assertTrue(all(key[k] != other[k] for k in key))

    def test_parallel_builds_only_share_published_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = kernel_paths(tmp, "env", "4090", (8, 9), "2.9", "12.8")
            a, b = [launch["isolate_builds"](store, Path(tmp)/name) for name in ("a", "b")]
            for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
                self.assertNotEqual(a[k], b[k])
            x, y = [Path(d["TORCHINDUCTOR_CACHE_DIR"]) for d in (a, b)]
            for folder in ("fxgraph", "aotautograd"):
                self.assertTrue((x/folder).samefile(y/folder))
            (x/"kernel.main_CxxBuild").mkdir()
            self.assertFalse((y/"kernel.main_CxxBuild").exists())

    def test_reuse_and_lock_change(self):
        helper = Path(__file__).resolve().parents[1]/"scripts/dlc/shared_env.sh"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            uv = base/"uv"
            uv.write_text("""#!/bin/bash
set -eu
if [[ "$1" == --version ]]; then echo 'uv test'; exit; fi
[[ "$*" == 'sync --locked --no-install-project --python 3.13' ]]
echo sync >> calls
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
ln -s /bin/true "$UV_PROJECT_ENVIRONMENT/bin/python"
""")
            uv.chmod(0o755)
            (base/"pyproject.toml").touch()
            env = dict(os.environ, UV_BIN=str(uv), PM_RUNTIME=str(base/"runtime"), RUN_DIR=tmp)
            for code in ["lock1", "lock1", "lock2"]:
                (base/"uv.lock").write_text(code)
                subprocess.run(["bash", "-euc", 'source "$1"', "test", str(helper)], cwd=tmp, env=env, check=True)
            self.assertEqual((base/"calls").read_text().splitlines(), ["sync", "sync"])
