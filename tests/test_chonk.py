import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'recipes/nemo-chonk-nano-95b-a7b-gguf'


def executable(path, body):
    path.write_text('#!/bin/sh\n' + body + '\n')
    path.chmod(0o755)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class ChonkCommand(unittest.TestCase):
    def run_chonk(self, env, command):
        script = f'source {shlex.quote(str(RECIPE / "chonk.sh"))}; {command}'
        return subprocess.run(['bash', '-c', script], cwd=ROOT, env=env,
                              text=True, capture_output=True, timeout=60)

    def test_pbs_overrides_and_invalid_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            trace = temp / 'qsub.trace'
            executable(temp / 'qsub', 'printf \'%s\\n\' "$*" >> "$CHONK_TEST_TRACE"; echo 42.pbs')
            executable(temp / 'qstat', 'exit 1')
            (temp / 'sif').touch()
            env = dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}',
                       CHONK_HOME=str(temp / 'home'), CHONK_SIF=str(temp / 'sif'),
                       CHONK_GGUF=str(temp / 'gguf'), CHONK_CTX='12345',
                       CHONK_PORT=str(free_port()), CHONK_TEMPLATE='none',
                       CHONK_NO_WAIT='1', CHONK_TEST_TRACE=str(trace))
            result = self.run_chonk(env, 'chonk up iq2_m 1')
            self.assertEqual(result.returncode, 0, result.stderr)
            submitted = trace.read_text()
            self.assertIn('CHONK_CTX=12345', submitted)
            self.assertIn(f'CHONK_PORT={env["CHONK_PORT"]}', submitted)
            self.assertIn('CHONK_TEMPLATE=none', submitted)
            self.assertIn(':ngpus=1,', submitted)

            result = self.run_chonk(env, 'chonk not-a-command')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('unknown command', result.stderr)
            result = self.run_chonk(env, 'chonk up iq2_m 2')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('iq2_m fits one GPU', result.stderr)

    def test_here_overrides_pi_arguments_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            trace = temp / 'apptainer.json'
            pidfile = temp / 'apptainer.pid'
            pi_trace = temp / 'pi.trace'
            executable(temp / 'nvidia-smi', 'printf \'0, 0\\n\'')
            executable(temp / 'pbsnodes', 'echo "resources_available.ngpus = 4"; echo "resources_assigned.ngpus = 0"')
            executable(temp / 'qsub', 'echo UNEXPECTED; exit 1')
            executable(temp / 'pi', 'echo "PI $*"; printf \'%s\\n\' "$*" >> "$CHONK_TEST_PI_TRACE"')
            (temp / 'apptainer').write_text('''#!/usr/bin/env python3
import http.server
import json
import os
from pathlib import Path
import sys

args = sys.argv
Path(os.environ['CHONK_TEST_TRACE']).write_text(json.dumps({'argv': args}))
Path(os.environ['CHONK_TEST_PIDFILE']).write_text(str(os.getpid()))
port = int(args[args.index('--port') + 1])
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *args):
        pass
http.server.HTTPServer(('127.0.0.1', port), Handler).serve_forever()
''')
            (temp / 'apptainer').chmod(0o755)
            (temp / 'sif').touch()
            model = temp / 'gguf/IQ2_M/NemoChonk-Nano-95B-A7B-Preview-IQ2_M'
            model.mkdir(parents=True)
            (model / 'NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf').touch()
            port = free_port()
            env = dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}',
                       CHONK_HOME=str(temp / 'home'), CHONK_SIF=str(temp / 'sif'),
                       CHONK_GGUF=str(temp / 'gguf'), CHONK_CTX='4096',
                       CHONK_PORT=str(port), CHONK_TEMPLATE='auto', CHONK_NO_WAIT='0',
                       CHONK_TEST_TRACE=str(trace), CHONK_TEST_PIDFILE=str(pidfile),
                       CHONK_TEST_PI_TRACE=str(pi_trace),
                       PI_CODING_AGENT_DIR=str(temp / 'agent'))
            env.pop('PBS_JOBID', None)
            env.pop('CUDA_VISIBLE_DEVICES', None)

            started = self.run_chonk(env, 'chonk up --here iq2_m 1')
            if started.returncode:
                logs = list((temp / 'home' / 'run').glob('*/*'))
                details = '\n'.join(f'{path}:\\n{path.read_text()}' for path in logs if path.is_file())
                self.fail(started.stderr + '\n' + details)
            self.assertEqual(started.returncode, 0, started.stderr)
            job = next((temp / 'home').glob('current-*')).read_text().strip()
            server_pid = int(pidfile.read_text())
            try:
                args = json.loads(trace.read_text())['argv']
                self.assertEqual(args[args.index('--ctx-size') + 1], '4096')
                self.assertEqual(args[args.index('--port') + 1], str(port))
                self.assertEqual(args[args.index('--chat-template-file') + 1],
                                 '/templates/mistralai-NemoChonk.jinja')
                self.assertIn(f'{RECIPE}/templates:/templates:ro', args)
                self.assertIn('LLAMA_CACHE=/chonk/cache/llama.cpp', args)

                pi = self.run_chonk(env, 'chonk pi --here 1 --thinking low')
                self.assertEqual(pi.returncode, 0, pi.stderr)
                self.assertIn('PI --model nemo-chonk/nemo-chonk-nano-95b-a7b --thinking low\n', pi.stdout)
                self.assertNotIn(' --thinking low 1\n', pi.stdout)
                self.assertEqual(pi_trace.read_text().strip(),
                                 '--model nemo-chonk/nemo-chonk-nano-95b-a7b --thinking low')
                config = json.loads((temp / 'agent/models.json').read_text())
                self.assertEqual(config['providers']['nemo-chonk']['models'][0]['contextWindow'], 4096)
                self.assertEqual(config['providers']['nemo-chonk']['models'][0]['maxTokens'], 4096)
            finally:
                stopped = self.run_chonk(env, 'chonk stop --here')

            self.assertEqual(stopped.returncode, 0, stopped.stderr)
            self.assertIn('Stopping', stopped.stdout)
            for _ in range(50):
                try:
                    os.kill(server_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail(f'apptainer server {server_pid} is still running')
            self.assertFalse((temp / 'home' / 'run' / job / 'endpoint').exists())

    def test_pi_config_leaves_invalid_structure_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / 'models.json'
            original = '{"providers": []}\n'
            models.write_text(original)
            result = subprocess.run(
                [str(RECIPE / 'pi_config.py'), 'http://node:8091/v1', str(Path(tmp) / 'key')],
                env=dict(os.environ, PI_CODING_AGENT_DIR=tmp), text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(models.read_text(), original)


if __name__ == '__main__':
    unittest.main()
