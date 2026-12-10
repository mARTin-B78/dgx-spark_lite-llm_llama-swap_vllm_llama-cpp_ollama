"""Recipe imports need no Docker, network, credentials or live config."""
import argparse
import contextlib
import importlib.util
import io
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('recipe_tool', ROOT / 'scripts/recipe_tool.py')
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

RECIPE = '''recipe_version: "2"
model: cyankiwi/GLM-4.7-Flash-AWQ-4bit
runtime: vllm
container: ghcr.io/spark-arena/dgx-vllm-eugr-nightly-tf5:latest
defaults:
  port: 8000
  host: 0.0.0.0
  tensor_parallel: 1
  gpu_memory_utilization: 0.7
  max_model_len: 202752
  max_num_batched_tokens: 4096
  max_num_seqs: 64
  tool_call_parser: glm47
  reasoning_parser: glm45
command: |
  vllm serve {model} \\
    --tool-call-parser {tool_call_parser} \\
    --reasoning-parser {reasoning_parser} \\
    --enable-auto-tool-choice \\
    --max-model-len {max_model_len} \\
    --max-num-batched-tokens {max_num_batched_tokens} \\
    --max-num-seqs {max_num_seqs} \\
    --gpu-memory-utilization {gpu_memory_utilization} \\
    -tp {tensor_parallel} \\
    --host {host} \\
    --port {port}
'''

class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.swap = self.root / 'swap.yaml'
        self.gateway = self.root / 'gateway.yaml'
        self.swap.write_text('# keep comment\nmodels: {}\n')
        self.gateway.write_text('general_settings:\n  secret: DO_NOT_PRINT\nmodel_list: []\n')
        self.args = argparse.Namespace(recipe='-', config=str(self.swap), litellm_config=str(self.gateway), as_name=None, network='container:llama-swap', hf_cache='/cache with spaces', apply=False)
    def tearDown(self):
        self.tmp.cleanup()
    def run_import(self, text=RECIPE):
        output = io.StringIO()
        with patch('sys.stdin', io.StringIO(text)), contextlib.redirect_stdout(output):
            tool.cmd_import_sparkrun(self.args)
        return output.getvalue()
    def block(self, **updates):
        recipe = tool.yaml.load(RECIPE)
        recipe.update(updates)
        return tool.build_block_from_sparkrun(recipe, 'my-model', 'container:llama-swap', '/cache')
    def test_preview_and_apply_stdin_idempotent(self):
        before = (self.swap.read_bytes(), self.gateway.read_bytes())
        output = self.run_import()
        self.assertNotIn('DO_NOT_PRINT', output)
        self.assertEqual(before, (self.swap.read_bytes(), self.gateway.read_bytes()))
        inodes = (self.swap.stat().st_ino, self.gateway.stat().st_ino)
        self.args.apply = True
        self.assertIn('Saved on disk only', self.run_import())
        self.assertEqual(inodes, (self.swap.stat().st_ino, self.gateway.stat().st_ino))
        self.assertIn('# keep comment', self.swap.read_text())
        self.assertEqual(len(list(self.root.glob('*.bak.*'))), 2)
        self.assertIn('no changes', self.run_import())
        cfg = tool.load(str(self.swap))
        block = cfg['models']['GLM-4.7-Flash-AWQ-4bit']
        args = shlex.split(block['cmd'])
        self.assertNotIn('/bin/bash', args)
        self.assertIn('${PORT}', args)
        self.assertEqual(block['useModelName'], 'cyankiwi/GLM-4.7-Flash-AWQ-4bit')
    def test_file_matches_stdin(self):
        expected = self.run_import()
        recipe = self.root / 'recipe.yaml'
        recipe.write_text(RECIPE)
        self.args.recipe = str(recipe)
        self.assertEqual(expected, self.run_import())
    def test_minimal_and_json(self):
        self.assertIn('--gpu-memory-utilization', self.block(command=None)['cmd'])
        command = '''vllm serve {model} --speculative-config '{"method":"mtp","num_speculative_tokens":1}' '''
        self.assertIn('{"method":"mtp"', self.block(command=command)['cmd'])
    def test_conflict_does_not_touch_files(self):
        self.swap.write_text('models:\n  GLM-4.7-Flash-AWQ-4bit:\n    cmd: existing\n')
        before = (self.swap.read_bytes(), self.gateway.read_bytes())
        self.args.apply = True
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.run_import()
        self.assertEqual(before, (self.swap.read_bytes(), self.gateway.read_bytes()))
    def test_denied_recipes(self):
        for change in ({'command':'vllm serve'}, {'command':'vllm serve --dtype auto {model}'}, {'runtime':'sglang'}, {'mods':['patch']}, {'command':'vllm serve x; echo bad'}, {'command':'bash -c evil'}, {'command':'vllm serve {unknown}'}, {'env':{'A;B':'x'}}, {'env':{'HF_TOKEN':'secret'}}, {'model':'/host/model'}, {'defaults':[]}, {'min_nodes':2}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.block(**change)
        for text in ('[]', 'null', 'model: [x]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.run_import(text)
    def test_explicit_command_without_served_flag_uses_actual_model(self):
        block = self.block(defaults={"served_model_name": "alias"}, command="vllm serve org/actual")
        self.assertEqual(block["useModelName"], "org/actual")
    def test_llama_cpp(self):
        block = self.block(runtime='llama-cpp', command='llama-server -hf {model} --port {port}')
        self.assertIn('--alias my-model', block['cmd'])
    def test_second_write_failure_rolls_back(self):
        before = (self.swap.read_bytes(), self.gateway.read_bytes())
        original = tool.shutil.copyfileobj
        calls = []
        def fail_second(source, target):
            calls.append(1)
            if len(calls) == 2:
                target.write(b'partial')
                raise OSError('simulated write failure')
            return original(source, target)
        self.args.apply = True
        with patch.object(tool.shutil, 'copyfileobj', side_effect=fail_second), self.assertRaises(OSError):
            self.run_import()
        self.assertEqual(before, (self.swap.read_bytes(), self.gateway.read_bytes()))

if __name__ == '__main__':
    unittest.main()
