"""Imageseal One-Click Deployment Kit verification tests (install.sh, Dockerfile, docker-compose, .env.example, action.yml)."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV232DeployKit(unittest.TestCase):
    def test_install_sh_syntax_help_and_invalid_profile_guard(self) -> None:
        script = REPO_ROOT / "install.sh"
        self.assertTrue(script.is_file(), "install.sh missing")
        # 1) Valid bash syntax
        res_n = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(res_n.returncode, 0, f"bash -n failed: {res_n.stderr}")
        # 2) --help exits 0
        res_h = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
        self.assertEqual(res_h.returncode, 0, res_h.stderr)
        self.assertIn("--profile", res_h.stdout)
        self.assertIn("--comfyui", res_h.stdout)
        # 3) Invalid profile fails cleanly with exit 1
        res_bad = subprocess.run(["bash", str(script), "--profile", "bogus"], capture_output=True, text=True)
        self.assertEqual(res_bad.returncode, 1)
        self.assertIn("Invalid --profile", res_bad.stderr)

    def test_dockerfile_and_dockerignore_security_hygiene(self) -> None:
        df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("ARG EXTRAS=core", df)
        self.assertIn("USER imageseal", df)
        self.assertIn("HEALTHCHECK", df)
        self.assertIn('ENTRYPOINT ["imageseal"]', df)

        di = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".env", di)
        self.assertIn(".venv", di)
        self.assertIn("__pycache__", di)

    def test_docker_compose_yaml_valid_and_read_only_input(self) -> None:
        raw = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        self.assertIn("services", data)
        svc = data["services"]["imageseal"]
        self.assertEqual(svc["image"], "imageseal:1.7.2")
        vols = svc["volumes"]
        self.assertTrue(any(":/data/in:ro" in v for v in vols), f"Input volume must be read-only: {vols}")
        self.assertIn("GEMINI_API_KEY", svc["environment"])
        self.assertIn("OPENAI_API_KEY", svc["environment"])

    def test_env_example_contains_no_real_secrets(self) -> None:
        lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        kv = {}
        for ln in lines:
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            kv[k.strip()] = v.strip()
        self.assertEqual(kv.get("GEMINI_API_KEY"), "")
        self.assertEqual(kv.get("OPENAI_API_KEY"), "")

    def test_action_yml_valid_and_shell_injection_safe(self) -> None:
        raw = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        self.assertEqual(data["runs"]["using"], "composite")
        self.assertIn("input_dir", data["inputs"])
        self.assertIn("policy", data["inputs"])
        self.assertIn("vlm_provider", data["inputs"])
        # Ensure shell run blocks never interpolate ${{ inputs.* }} directly (must go through env:)
        for step in data["runs"]["steps"]:
            run_block = step.get("run", "")
            self.assertNotIn("${{ inputs.", run_block, f"Direct input interpolation in shell run: {step.get('name')}")
            self.assertNotIn("${{ github.event.", run_block)


    def test_imageseal_doctor_json_readout_no_secret_leak_and_model_guard(self) -> None:
        import contextlib
        import io
        import json
        import os
        import tempfile
        from unittest.mock import patch

        from imageseal.cli import main as cli_main

        # 1. Default doctor readout must report pillow floor & never leak API key value
        secret_val = "sk-SUPER-SECRET-NEVER-PRINT-99999"
        buf = io.StringIO()
        with patch.dict(os.environ, {"GEMINI_API_KEY": secret_val}, clear=False):
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["doctor", "--vlm-api-key-env", "GEMINI_API_KEY"])
        self.assertEqual(rc, 0)
        raw_out = buf.getvalue()
        self.assertNotIn(secret_val, raw_out, "API key value leaked in imageseal doctor output!")
        data = json.loads(raw_out)
        self.assertTrue(data["pillow"]["meets_floor"])
        self.assertTrue(data["vlm_env"]["configured"])
        self.assertIn("onnxruntime", data["extras"])
        self.assertIn("rapidocr", data["extras"])

        # 2. Missing or symlinked model path fails cleanly with rc=1
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            missing = tmp_p / "missing.onnx"
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli_main(["doctor", "--face-det-model", str(missing)])
            self.assertEqual(rc2, 1)
            d2 = json.loads(buf2.getvalue())
            self.assertFalse(d2["ready"])
            self.assertFalse(d2["models"]["face_det_model"]["ok"])

if __name__ == "__main__":
    unittest.main()
