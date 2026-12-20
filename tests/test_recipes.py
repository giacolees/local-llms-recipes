import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
# The vLLM runtime matrix only applies to recipes with a serve.sh entrypoint.
# GGUF recipes such as nemo-chonk have their own job.sh/command lifecycle.
SINGLES = [p for p in (ROOT / 'recipes').iterdir()
           if not (p / 'cluster_up.sh').is_file() and (p / 'serve.sh').is_file()]


def invoke(script, *args, **env):
    return subprocess.run([str(ROOT / script), *args], env=dict(os.environ, **env),
                          text=True, capture_output=True)


class Recipes(unittest.TestCase):
    def test_runtime_profile_matrix(self):
        for recipe in SINGLES:
            for profile in ('4xa100', '2xa6000', '4xa6000'):
                for runtime in ('docker', 'singularity', 'apptainer'):
                    with self.subTest(recipe=recipe.name, profile=profile, runtime=runtime):
                        result = invoke(recipe / 'serve.sh', '--max-num-seqs', '2',
                                        DRY_RUN='1', LLM_HW_PROFILE=profile, LLM_RUNTIME=runtime,
                                        VLLM_MODEL='/weights/model with spaces',
                                        VLLM_IMAGE='vllm/vllm-openai:test', MAX_MODEL_LEN='4096')
                        self.assertEqual(result.returncode, 0, result.stderr)
                        args = shlex.split(result.stdout)
                        self.assertEqual(args[args.index('--max-model-len') + 1], '4096')
                        self.assertIn('/weights/model with spaces', args)
                        self.assertEqual(args[-2:], ['--max-num-seqs', '2'])
                        self.assertIn('vllm.entrypoints.openai.api_server', args)

    def test_replica_placement_and_defaults(self):
        for runtime in ('docker', 'singularity', 'apptainer'):
            result = invoke('recipes/qwen3.5-2b/run.sh', DRY_RUN='1',
                            LLM_RUNTIME=runtime, LLM_HW_PROFILE='2xa6000')
            self.assertEqual(result.returncode, 0, result.stderr)
            for i in range(4):
                self.assertIn(f'vllm-qwen3.5-2b-{i}', result.stdout)
                self.assertIn(str(8900 + i), result.stdout)
            if runtime == 'docker':
                commands = [shlex.split(line.removeprefix('DRY-RUN:')) for line in result.stdout.splitlines()]
                self.assertEqual([cmd[cmd.index('--gpus')+1] for cmd in commands],
                                 ['"device=0"', '"device=1"', '"device=0"', '"device=1"'])

    def test_tensor_parallel_gpu_selection(self):
        result = invoke('recipes/qwen3.6-35b-a3b/run.sh', DRY_RUN='1',
                        LLM_RUNTIME='docker', LLM_HW_PROFILE='2xa6000')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = shlex.split(result.stdout.removeprefix('DRY-RUN:'))
        self.assertEqual(args[args.index('--gpus')+1], '"device=0,1"')
        self.assertEqual(args[args.index('--tensor-parallel-size')+1], '2')

    def test_overrides_and_budget_validation(self):
        result = invoke('recipes/qwen3.5-2b/run.sh', '20', DRY_RUN='1', LLM_HW_PROFILE='2xa6000')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exceeds', result.stderr)
        result = invoke('recipes/qwen3.5-2b/serve.sh', DRY_RUN='1', LLM_HW_PROFILE='2xa6000',
                        MODEL='custom/checkpoint', TP='2', REPLICAS='1', GPU_MEM_UTIL='0.6')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = shlex.split(result.stdout)
        self.assertEqual(args[args.index('--model')+1], 'custom/checkpoint')
        self.assertEqual(args[args.index('--gpu-memory-utilization')+1], '0.6')

    def test_disjoint_slices_and_granted_gpus(self):
        def gpus(**env):
            result = invoke('recipes/qwen4-35b-a3b/run.sh', DRY_RUN='1', LLM_RUNTIME='docker',
                            LLM_HW_PROFILE='4xa100', **env)
            self.assertEqual(result.returncode, 0, result.stderr)
            commands = [shlex.split(line) for line in result.stdout.splitlines()]
            return [cmd[cmd.index('--gpus')+1].strip('"').removeprefix('device=') for cmd in commands]
        self.assertEqual(gpus(), ['0', '1', '2', '3'])
        for variant in ('int4', 'fp8'):  # chat needs the repository's own encoder
            result = invoke('recipes/qwen4-35b-a3b/serve.sh', DRY_RUN='1', LLM_HW_PROFILE='4xa100',
                            VLLM_IMAGE='x', VARIANT=variant)
            self.assertIn('--trust-remote-code', result.stdout)
        self.assertEqual(gpus(VARIANT='fp8'), ['0,1', '2,3'])
        self.assertEqual(gpus(GPU_DEVICES='1,3'), ['1', '3'])
        self.assertEqual(gpus(GPU_DEVICES='1,3', VARIANT='fp8'), ['1,3'])

    def test_qwen4_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            for name, body in (('qsub', 'echo "$@" >> "$TRACE"; echo 42.pbs'),
                               ('qstat', # Like the real one: an empty job ID lists every job.
                                '[ -n "$2" ] || { echo "job_state = R"; exit; }; [ -e "$STATE" ] && cat "$STATE"')):
                (temp / name).write_text(f'#!/bin/sh\n{body}\n')
                (temp / name).chmod(0o755)
            (temp / 'sif').touch()
            env = dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}', TRACE=str(temp / 'trace'),
                       STATE=str(temp / 'state'), Q4_HOME=str(temp / 'home'), Q4_SIF=str(temp / 'sif'),
                       Q4_NO_WAIT='1')

            def run(args):
                return subprocess.run(['bash', '-c', f'source recipes/qwen4-35b-a3b/qwen4.sh; qwen4 {args}'],
                                      cwd=ROOT, env=env, text=True, capture_output=True)
            for args, want in (('up', ('int4', 4)), ('up 2', ('int4', 2)), ('up fp8 2', ('fp8', 2)),
                               ('up 1 int4', ('int4', 1))):
                result = run(args)
                self.assertEqual(result.returncode, 0, result.stderr)
                last = (temp / 'trace').read_text().splitlines()[-1]
                self.assertIn(f'Q4_VARIANT={want[0]},Q4_GPUS={want[1]},', last)
                self.assertIn(f':ngpus={want[1]},', last)
            submitted = (temp / 'trace').read_text()
            for args in ('up fp8 1', 'up fp8 3', 'up 5', 'up 0', 'up int8'):
                self.assertNotEqual(run(args).returncode, 0, args)
            (temp / 'state').write_text('    job_state = Q\n')
            self.assertIn('already submitted', run('up').stderr)
            self.assertEqual((temp / 'trace').read_text(), submitted)
            self.assertEqual((temp / 'home/api_key').stat().st_mode & 0o777, 0o600)

    def test_pi_config_preserves_other_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / 'models.json'
            def run():
                return invoke('recipes/qwen4-35b-a3b/pi_config.py',
                              'http://node:1/v1', '/keys/api key', PI_CODING_AGENT_DIR=tmp)
            models.write_text('{"providers": {"other": {"baseUrl": "x"}}, "keep": 1}')
            self.assertEqual(run().returncode, 0)
            config = json.loads(models.read_text())
            self.assertEqual((config['keep'], config['providers']['other']), (1, {'baseUrl': 'x'}))
            self.assertEqual(config['providers']['qwen4']['baseUrl'], 'http://node:1/v1')
            self.assertEqual(config['providers']['qwen4']['apiKey'], "!cat '/keys/api key'")
            models.write_text('{ broken')
            self.assertNotEqual(run().returncode, 0)
            self.assertEqual(models.read_text(), '{ broken')

    def test_pick_gpus(self):
        def pick(wanted, assigned, used, total=4, cvd='', mine=''):
            script = f"""source recipes/qwen4-35b-a3b/pick_gpus.sh
pbsnodes() {{ printf '  resources_available.ngpus = {total}\\n  resources_assigned.ngpus = {assigned}\\n'; }}
nvidia-smi() {{ printf '%s\\n' {' '.join(f"'{i}, {m}'" for i, m in enumerate(used))}; }}
pick_gpus {wanted} {mine}"""
            result = subprocess.run(['bash', '-c', script], cwd=ROOT, text=True, capture_output=True,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=cvd))
            return result.stdout.strip() if result.returncode == 0 else None
        self.assertEqual(pick(4, 4, [0, 0, 0, 0]), '0,1,2,3')
        self.assertEqual(pick(2, 2, [0, 0, 0, 0]), '0,1')          # alone on the node
        self.assertEqual(pick(2, 4, [30000, 0, 30000, 0]), '1,3')  # the other job is busy
        self.assertEqual(pick(1, 2, [30000, 0, 0, 0]), '1')
        self.assertIsNone(pick(2, 4, [0, 0, 0, 0]))                # the other job is idle
        self.assertIsNone(pick(4, 4, [0, 900, 0, 0]))              # an intruder
        self.assertIsNone(pick(2, 0, [0, 0, 0, 0]))
        self.assertEqual(pick(2, 4, [0, 0, 0, 0], cvd='2,3'), '2,3')
        self.assertIsNone(pick(2, 4, [0, 0, 0, 0], cvd='2'))
        # Started by hand: inside a 4-GPU session, then outside PBS.
        self.assertEqual(pick(2, 4, [0, 0, 0, 0], mine=4), '0,1')
        self.assertIsNone(pick(4, 4, [0, 0, 0, 0], mine=2))
        self.assertEqual(pick(2, 2, [30000, 0, 30000, 0], mine=0), '1,3')
        # Outside PBS (mine=0) ignores PBS assignments and takes any idle GPUs.
        self.assertEqual(pick(1, 4, [0, 0, 0, 0], mine=0), '0')
        self.assertEqual(pick(1, 4, [0, 0, 0, 0], mine=0, cvd='0'), '0')
        self.assertIsNone(pick(2, 4, [30000, 30000, 30000, 0], mine=0))

    def test_up_here_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            stubs = {
                'pbsnodes': 'echo "resources_available.ngpus = 4"; echo "resources_assigned.ngpus = $ASSIGNED"',
                'nvidia-smi': 'printf "0, 0\\n1, 0\\n2, 0\\n3, 0\\n"',
                'qstat': 'echo "Resource_List.ngpus = 2"',
                'pi': 'echo "PI $*"',
                'qsub': 'echo UNEXPECTED; exit 1'}
            for name, body in stubs.items():
                (temp / name).write_text(f'#!/bin/sh\n{body}\n')
            # Stands in for vLLM and the proxy: serves /health on the requested port.
            (temp / 'apptainer').write_text('''#!/usr/bin/env python3
import http.server, sys
a = sys.argv
port = int(a[a.index('/recipe/proxy.py') + 1] if '/recipe/proxy.py' in a else a[len(a) - a[::-1].index('--port')])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.end_headers()
    def log_message(self, *x): pass
http.server.HTTPServer(('', port), H).serve_forever()
''')
            for stub in temp.iterdir():
                stub.chmod(0o755)
            (temp / 'sif').touch()
            env = dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}', Q4_HOME=str(temp / 'home'),
                       Q4_SIF=str(temp / 'sif'), HF_HOME=str(temp / 'hf'), ASSIGNED='2',
                       PI_CODING_AGENT_DIR=str(temp / 'agent'))
            env.pop('CUDA_VISIBLE_DEVICES', None)
            env.pop('PBS_JOBID', None)
            def run(args, **extra):
                return subprocess.run(['bash', '-c', f'source recipes/qwen4-35b-a3b/qwen4.sh; qwen4 {args}'],
                                      cwd=ROOT, env=dict(env, **extra), text=True, capture_output=True, timeout=60)
            # Inside a PBS session, another job's idle GPUs still block ambiguous selection.
            refused = run('up --here 2', ASSIGNED='4', PBS_JOBID='9.pbs')
            self.assertNotEqual(refused.returncode, 0)  # 4 idle, 2 of them another job's
            started = run('pi --here 2 --thinking low', ASSIGNED='2', PBS_JOBID='9.pbs', CUDA_VISIBLE_DEVICES='1,2')
            try:
                self.assertEqual(started.returncode, 0, started.stderr)
                self.assertIn('Ready:', started.stdout)
                self.assertIn('PI --model qwen4/qwen4-35b-a3b --thinking low\n', started.stdout)
                job = (temp / 'home/current').read_text().strip()
                pid = int((temp / 'home/run' / job / 'pid').read_text())
                self.assertNotEqual(os.getpgid(pid), os.getpgid(0))  # Ctrl-C must not reach it
                again = run('pi --here')
                self.assertIn('already running', again.stdout)
                self.assertIn('PI --model', again.stdout)
                self.assertIn('already submitted', run('up --here 2').stderr)
                self.assertIn('already submitted', run('bench --here').stderr)
                for flag in ('', ' --here'):
                    self.assertIn('Ready:', run('status' + flag).stdout)
                    self.assertIn('OPENAI_BASE_URL=http://', run('env' + flag).stdout)
                # A PBS server becomes the latest one; --here still finds this node's.
                (temp / 'home/current').write_text('7.pbs\n')
                self.assertNotIn('Ready:', run('status').stdout)
                self.assertIn('Ready:', run('status --here').stdout)
            finally:
                stopped = run('stop --here')
            self.assertIn('Stopping', stopped.stdout)
            for _ in range(40):
                if run('status --here').returncode:
                    break
                time.sleep(0.25)
            self.assertIn('Not running', run('status --here').stdout)
            left = subprocess.run(['pgrep', '-f', str(temp / 'apptainer')], text=True, capture_output=True)
            self.assertEqual(left.stdout, '', 'servers left behind')

    def test_alias_and_discovery(self):
        command = 'source scripts/vllm-docker/lib.sh; recipe_keys'
        keys = subprocess.check_output(['bash', '-c', command], cwd=ROOT, text=True).splitlines()
        self.assertEqual(len(keys), 11)
        self.assertIn('Qwen3.6-27B', keys)
        result = invoke('vllm-docker/run-model.sh', 'qwen3.6-27b', '1', DRY_RUN='1', LLM_HW_PROFILE='2xa6000')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Qwen/Qwen3.6-27B', result.stdout)

    def test_cluster_matrix(self):
        for runtime in ('docker', 'singularity', 'apptainer'):
            for script in ('cluster_up.sh', 'serve.sh', 'status.sh', 'stop.sh'):
                with self.subTest(runtime=runtime, script=script):
                    result = invoke(f'recipes/Qwen3.8-27B-Cluster/{script}', DRY_RUN='1',
                                    LLM_RUNTIME=runtime, LLM_HW_PROFILE='4xa6000')
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if script == 'serve.sh':
                        self.assertIn('pipeline-parallel-size', result.stdout)
                        self.assertIn('qwen3.8-27b', result.stdout)
                    elif script == 'cluster_up.sh':
                        self.assertIn('10.0.0.2', result.stdout)
                        self.assertIn('10.0.0.3', result.stdout)
                        self.assertIn('--num-gpus', result.stdout)

    def test_benchmark_endpoint_resolution(self):
        for recipe, profile, model, port in [
                ('qwen3.5-2b', '2xa6000', 'Qwen/Qwen3.5-2B', '8900'),
                ('Qwen3.6-27B', '4xa100', 'Qwen/Qwen3.6-27B', '8600'),
                ('Qwen3.8-27B-Cluster', '4xa6000', 'qwen3.8-27b', '8000')]:
            result = invoke('benchmarks/run.sh', recipe, DRY_RUN='1', LLM_HW_PROFILE=profile,
                            MODEL_REVISION='test-revision', VLLM_IMAGE='test/image:tag')
            self.assertEqual(result.returncode, 0, result.stderr)
            args = shlex.split(result.stdout)
            self.assertEqual(args[args.index('--model')+1], model)
            self.assertTrue(args[args.index('--base-url')+1].endswith(':'+port))

    def test_runtime_execution_without_gpus(self):
        # Exercise the real lifecycle branch with instrumented runtime binaries.
        # No daemon, instance, network, or GPU is used.
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            stub = temp / 'docker'
            stub.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['RUNTIME_TRACE'], 'a') as stream:
    stream.write(json.dumps({'argv':sys.argv, 'gpu':os.environ.get('APPTAINERENV_CUDA_VISIBLE_DEVICES')}) + "\\n")
if sys.argv[1:2] == ['ps']: print('fake-container')
''')
            stub.chmod(0o755)
            for name in ('singularity', 'apptainer'):
                (temp / name).symlink_to(stub)
            sif = temp / 'test.sif'
            sif.touch()
            trace = temp / 'trace.jsonl'
            for runtime in ('docker', 'singularity', 'apptainer'):
                with self.subTest(runtime=runtime):
                    trace.write_text('')
                    env = dict(PATH=str(temp)+os.pathsep+os.environ['PATH'],
                               RUNTIME_TRACE=str(trace), LLM_RUNTIME=runtime,
                               LLM_HW_PROFILE='2xa6000', VLLM_SIF=str(sif),
                               NO_WAIT='1', HF_HOME=str(temp / 'hf'), LOG_DIR=str(temp / 'logs'),
                               DRY_RUN='0')
                    start = invoke('recipes/qwen3.5-2b/run.sh', '2', **env)
                    self.assertEqual(start.returncode, 0, start.stderr)
                    records = [json.loads(line) for line in trace.read_text().splitlines()]
                    starts = [r for r in records if r['argv'][1:2] == ['run'] or r['argv'][1:3] == ['instance', 'start']]
                    self.assertEqual(len(starts), 2)
                    if runtime != 'docker':
                        self.assertEqual([r['gpu'] for r in starts], ['0', '1'])
                    stop = invoke('recipes/qwen3.5-2b/stop.sh', **env)
                    self.assertEqual(stop.returncode, 0, stop.stderr)

    def test_invalid_profile(self):
        result = invoke('recipes/Qwen3.6-27B/serve.sh', DRY_RUN='1', LLM_HW_PROFILE='missing')
        self.assertEqual(result.returncode, 2)

    def test_summary_preserves_missing_metrics(self):
        spec = importlib.util.spec_from_file_location('summary', ROOT / 'benchmarks/summarize.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'results/4xa6000/Qwen3.8-27B-Cluster/singularity/run'
            run.mkdir(parents=True)
            (run / 'metadata.json').write_text(json.dumps(dict(profile='4xa6000', recipe='Qwen3.8-27B-Cluster', runtime='singularity')))
            (run / 'result.json').write_text(json.dumps(dict(completed=10, failed=1, output_throughput=42)))
            rows = module.summarize(root)
            self.assertEqual(rows[0]['output_throughput'], 42)
            self.assertEqual(rows[0]['failed'], 1)
            self.assertEqual(rows[0]['mean_ttft_ms'], '')

    def test_shell_syntax(self):
        for script in ROOT.rglob('*.sh'):
            if '.git' not in script.parts and '.agent' not in script.parts:
                subprocess.run(['bash', '-n', str(script)], check=True)
