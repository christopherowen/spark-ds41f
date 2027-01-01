"""CPU-only fixtures for the TileLang collective's packed-row contract."""
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('collective_probe', ROOT / 'scripts/probe_collectives.py')
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class CommunicatorPolicyTest(unittest.TestCase):
    def comm(self, **changes):
        fields = dict(pynccl_comm=None, _roce_only_policy=True,
                      roce_ar_comm=SimpleNamespace(disabled=False, direct_mesh=object()))
        return SimpleNamespace(**{**fields, **changes})

    def test_roce_only_requires_its_active_mesh_and_absent_pynccl(self):
        env = {'VLLM_DISABLE_PYNCCL': '1', 'SPARKNET_ROCE_DIRECT_MESH_MB': '544'}
        self.assertEqual(probe.communicator_policy(self.comm(), env), 'roce-only')
        for changes in (
            {'_roce_only_policy': False}, {'pynccl_comm': SimpleNamespace(disabled=False)},
            {'roce_ar_comm': None},
            {'roce_ar_comm': SimpleNamespace(disabled=True, direct_mesh=object())},
            {'roce_ar_comm': SimpleNamespace(disabled=False, direct_mesh=None)},
        ):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                probe.communicator_policy(self.comm(**changes), env)

    def test_other_profiles_still_require_pynccl(self):
        for nccl in (None, SimpleNamespace(disabled=True)):
            with self.assertRaisesRegex(RuntimeError, 'PyNCCL communicator is unavailable'):
                probe.communicator_policy(self.comm(pynccl_comm=nccl), {})
        self.assertEqual(probe.communicator_policy(
            self.comm(pynccl_comm=SimpleNamespace(disabled=False)), {}), 'pynccl')


class PackedShapeTest(unittest.TestCase):
    def test_exact_payload_becomes_packed_rows_without_inflation(self):
        self.assertTrue(callable(getattr(probe, 'packed_shape', None)),
                        'probe must generate packed 2D shapes')
        for itemsize in (2, 4):
            pack = 16 // itemsize
            for elements in (pack, 17 * pack, 1024, 2 * 1024 * 1024,
                             5120, 17 * 5120, 5242880):
                with self.subTest(itemsize=itemsize, elements=elements):
                    rows, width = probe.packed_shape(elements, itemsize)
                    self.assertEqual(rows * width, elements)
                    self.assertEqual(width * itemsize % 16, 0)
                    # Mirrors all_reduce_rank_order's padded rows and zero_ slice:
                    # both the start address offset and fill size must be packs.
                    for world in (2, 3, 4, 5, 6, 7, 8):
                        padded = -(-rows // world) * world
                        self.assertEqual(rows * width * itemsize % 16, 0)
                        self.assertEqual((padded - rows) * width * itemsize % 16, 0)
            self.assertEqual(probe.packed_shape(17 * 5120, itemsize), (17, 5120))


    def test_scalar_payloads_are_explicitly_unsupported_not_rounded(self):
        for itemsize in (2, 4):
            for elements in (0, 1, 17, -8):
                with self.subTest(elements=elements, itemsize=itemsize):
                    with self.assertRaisesRegex(ValueError, 'whole 16-byte packs'):
                        probe.packed_shape(elements, itemsize)
        with self.assertRaises(ValueError):
            probe.packed_shape(64, 3)


    def test_correctness_cases_cover_tiny_model_rows_and_exact_dispatch_packs(self):
        self.assertTrue(callable(getattr(probe, 'correctness_shapes', None)),
                        'correctness must enumerate packed model-compatible shapes')
        limits = (2097152, 4194304, 1048576)
        for itemsize in (2, 4):
            shapes = probe.correctness_shapes(itemsize, limits)
            self.assertEqual(shapes, sorted(set(shapes)))
            self.assertTrue({(1, 16 // itemsize), (17, 16 // itemsize),
                             (1, 5120), (17, 5120), (205, 5120)} <= set(shapes))
            payloads = {rows * width * itemsize for rows, width in shapes}
            for limit in limits:
                self.assertTrue({limit - 16, limit, limit + 16} <= payloads)
            self.assertIn(1024 * itemsize, payloads)
            self.assertIn(2 * 1024 * 1024 * itemsize, payloads)
            self.assertLessEqual(max(payloads), max(2 * 1024 * 1024 * itemsize, max(limits) + 16))
            for rows, width in shapes:
                self.assertGreater(rows, 0)
                self.assertEqual(width * itemsize % 16, 0)


class _FakeDType:
    def __init__(self, name: str, itemsize: int) -> None:
        self._name = name
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return self._name

    __str__ = __repr__


class _FakeTensor:
    def __init__(self, values: list[float], shape: tuple[int, ...], dtype: _FakeDType) -> None:
        self.values = list(values)
        self.shape = tuple(shape)
        self.dtype = dtype

    def __mod__(self, mod: int) -> '_FakeTensor':
        return _FakeTensor([v % mod for v in self.values], self.shape, self.dtype)

    def __add__(self, other) -> '_FakeTensor':
        if isinstance(other, _FakeTensor):
            return _FakeTensor([a + b for a, b in zip(self.values, other.values)], self.shape, self.dtype)
        return _FakeTensor([v + other for v in self.values], self.shape, self.dtype)

    def __mul__(self, other) -> '_FakeTensor':
        return _FakeTensor([v * other for v in self.values], self.shape, self.dtype)

    def add_(self, inc: float) -> '_FakeTensor':
        for i, v in enumerate(self.values):
            self.values[i] = v + inc
        return self

    def to(self, target) -> '_FakeTensor':
        if isinstance(target, _FakeDType):
            return _FakeTensor(self.values, self.shape, target)
        return _FakeTensor(self.values, self.shape, self.dtype)

    def reshape(self, shape: tuple[int, ...]) -> '_FakeTensor':
        return _FakeTensor(self.values, shape, self.dtype)


class ProbeLifecycleAndTimingTest(unittest.TestCase):
    def _run_probe(self, *, roce: bool = True, attr_name: str = 'roce_ar_comm', benchmark: bool = True,
                   roce_only: bool = False, eager_rs: bool = False):
        import contextlib
        import io
        import json
        import os
        import sys
        import types
        from unittest import mock

        events: list[str] = []
        bf16 = _FakeDType('torch.bfloat16', 2)
        fp32 = _FakeDType('torch.float32', 4)
        world_size = 2
        rank = 0
        total = world_size * (world_size + 1) // 2
        active_capture: list[list] = []

        class _FakeGraph:
            def __init__(self) -> None:
                self._ops: list = []

            def replay(self) -> None:
                events.append('graph.replay')
                for op in self._ops:
                    op()

        class _FakeEvent:
            def __init__(self, role: str) -> None:
                self.role = role

            def record(self) -> None:
                events.append(f'{self.role}.record')

            def synchronize(self) -> None:
                events.append(f'{self.role}.synchronize')

            def elapsed_time(self, _other) -> float:
                return 2.56

        event_roles = iter(['start', 'end'] * 128)

        @contextlib.contextmanager
        def _graph_ctx(graph: _FakeGraph, stream=None):
            del stream
            active_capture.append(graph._ops)
            try:
                yield
            finally:
                active_capture.pop()

        def _numel(shape: tuple[int, ...]) -> int:
            n = 1
            for dim in shape:
                n *= dim
            return n

        fake_cuda = types.SimpleNamespace(
            set_device=lambda _idx: None,
            synchronize=lambda: events.append('cuda.synchronize'),
            CUDAGraph=_FakeGraph,
            graph=_graph_ctx,
            Event=lambda enable_timing=False: _FakeEvent(next(event_roles)),
        )

        def _assert_close(actual: _FakeTensor, expected: _FakeTensor, rtol=0, atol=0):
            del rtol, atol
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.values, expected.values)

        fake_dist = types.ModuleType('torch.distributed')
        fake_dist.all_reduce = lambda tensor: setattr(tensor, 'values', [float(total) for _ in tensor.values])
        fake_dist.broadcast = lambda tensor, src=0: None
        fake_dist.barrier = lambda group=None: events.append(f'barrier:{group}')
        if roce_only:
            def refused(*args, **kwargs):
                raise AssertionError('RoCE-only probe reached the torch GPU process group')
            fake_dist.all_reduce = fake_dist.broadcast = refused

        fake_torch = types.ModuleType('torch')
        fake_torch.bfloat16 = bf16
        fake_torch.float32 = fp32
        fake_torch.uint8 = _FakeDType('torch.uint8', 1)
        fake_torch.cuda = fake_cuda
        fake_torch.distributed = fake_dist
        fake_torch.device = lambda spec: spec
        fake_torch.tensor = lambda vals, device=None, dtype=fp32: _FakeTensor([float(v) for v in vals], (len(vals),), dtype)
        fake_torch.arange = lambda n, device=None, dtype=fp32: _FakeTensor([float(i) for i in range(n)], (n,), dtype)
        fake_torch.full = lambda shape, val, device=None, dtype=fp32: _FakeTensor([float(val)] * _numel(shape), shape, dtype)
        fake_torch.full_like = lambda t, val: _FakeTensor([float(val)] * len(t.values), t.shape, t.dtype)
        fake_torch.cat = lambda tensors: _FakeTensor(
            [v for t in tensors for v in t.values],
            (sum(t.shape[0] for t in tensors), *tensors[0].shape[1:]),
            tensors[0].dtype,
        )
        fake_torch.testing = types.SimpleNamespace(assert_close=_assert_close)

        ops_posted = 10

        class _FakeRuntime:
            topology = 'ring4'
            max_size = 2097152
            max_gather_bytes = 2097152
            dispatch_max_bytes = 1048576

            should_allreduce = staticmethod(lambda _input: True)
            should_all_gather = staticmethod(lambda _input, dim=0: True)
            # Matches the real runtime: a tiled large transfer is admissible
            # eagerly and becomes unsupported only while capture is active.
            should_reduce_scatter = staticmethod(lambda _input, dim=0: not (eager_rs and active_capture))

            @staticmethod
            def stats():
                return {
                    'ops_posted': ops_posted,
                    'dispatch_max_bytes': 1048576,
                    'last_seq': ops_posted,
                    'hcas': ['rocep1s0f0'],
                    'bytes_posted_per_hca': [ops_posted * 128],
                }

        class _FakeAdapter:
            disabled = False
            _runtime = _FakeRuntime()
            direct_mesh = object()

            @staticmethod
            def check_health():
                events.append('adapter.check_health')

            @staticmethod
            def close():
                events.append('adapter.close')

        communicator = types.SimpleNamespace(
            pynccl_comm=None if roce_only else types.SimpleNamespace(disabled=False),
            _roce_only_policy=roce_only,
        )
        if roce:
            setattr(communicator, attr_name, _FakeAdapter())

        def _all_reduce(local: _FakeTensor) -> _FakeTensor:
            nonlocal ops_posted
            out = _FakeTensor([0.0] * len(local.values), local.shape, local.dtype)

            def _compute():
                nonlocal ops_posted
                ops_posted += 1
                # local = pattern + rank + 1 (+ step), peer 1 = local + (1 - rank)
                out.values[:] = [v * world_size + (total - world_size * (rank + 1)) for v in local.values]

            _compute()
            if active_capture:
                active_capture[-1].append(_compute)
            return out

        def _all_gather(local: _FakeTensor, dim: int = 0) -> _FakeTensor:
            del dim
            out = _FakeTensor([0.0] * (len(local.values) * world_size),
                              (local.shape[0] * world_size, *local.shape[1:]), local.dtype)

            def _compute():
                vals: list[float] = []
                for peer in range(world_size):
                    vals.extend(v + (peer - rank) for v in local.values)
                out.values[:] = vals

            _compute()
            if active_capture:
                active_capture[-1].append(_compute)
            return out

        def _reduce_scatter(scattered: _FakeTensor, dim: int = 0) -> _FakeTensor:
            del dim
            if eager_rs and active_capture:
                raise AssertionError('oversized DirectMesh reduce-scatter was captured')
            chunk = len(scattered.values) // world_size
            out = _FakeTensor([0.0] * chunk, (scattered.shape[0] // world_size, *scattered.shape[1:]), scattered.dtype)

            def _compute():
                base_slice = scattered.values[rank * chunk:(rank + 1) * chunk]
                out.values[:] = [v * world_size + (total - world_size * (rank + 1)) for v in base_slice]

            _compute()
            if active_capture:
                active_capture[-1].append(_compute)
            return out

        tp_group = types.SimpleNamespace(
            cpu_group='tp_cpu_group',
            device_communicator=communicator,
            all_reduce=_all_reduce,
            all_gather=_all_gather,
            reduce_scatter=_reduce_scatter,
            broadcast=lambda tensor, src=0: tensor,
        )

        fake_vllm = types.ModuleType('vllm')
        fake_vllm_config = types.ModuleType('vllm.config')
        fake_vllm_config.VllmConfig = lambda: object()
        fake_vllm_config.set_current_vllm_config = lambda _cfg: contextlib.nullcontext()

        fake_vllm_dist = types.ModuleType('vllm.distributed')
        fake_parallel_state = types.ModuleType('vllm.distributed.parallel_state')
        fake_parallel_state.set_custom_all_reduce = lambda enabled: events.append(f'set_custom_all_reduce:{enabled}')
        fake_parallel_state.init_distributed_environment = lambda **_kw: events.append('init_distributed_environment')
        fake_parallel_state.initialize_model_parallel = lambda **_kw: events.append('initialize_model_parallel')
        fake_parallel_state.get_tp_group = lambda: tp_group

        @contextlib.contextmanager
        def _graph_capture(device=None):
            del device
            yield types.SimpleNamespace(stream='capture_stream')

        fake_parallel_state.graph_capture = _graph_capture
        fake_parallel_state.destroy_model_parallel = lambda: events.append('destroy_model_parallel')
        fake_parallel_state.destroy_distributed_environment = lambda: events.append('destroy_distributed_environment')

        fake_sparknet = types.ModuleType('sparknet')
        fake_oneshot = types.ModuleType('sparknet.oneshot')
        fake_oneshot.wake_proxies = lambda: events.append('wake_proxies')

        stdout = io.StringIO()
        real_print = print

        def _capturing_print(*args, **kwargs):
            text = ' '.join(str(a) for a in args)
            if '"passed": true' in text:
                events.append('print_passed')
            kwargs = dict(kwargs)
            kwargs['file'] = stdout
            real_print(*args, **kwargs)

        argv = [
            'probe_collectives.py',
            '--rank', str(rank),
            '--world-size', str(world_size),
            '--master-addr', '127.0.0.1',
            '--master-port', '29999',
            '--lengths', '64',
        ]
        if benchmark:
            argv.append('--benchmark')

        env = {'SPARKNET_ROCE_TOPOLOGY': 'ring4'} if roce else {}
        if roce_only:
            env.update(VLLM_DISABLE_PYNCCL='1', SPARKNET_ROCE_DIRECT_MESH_MB='544')
        modules = {
            'torch': fake_torch,
            'torch.distributed': fake_dist,
            'vllm': fake_vllm,
            'vllm.config': fake_vllm_config,
            'vllm.distributed': fake_vllm_dist,
            'vllm.distributed.parallel_state': fake_parallel_state,
            'sparknet': fake_sparknet,
            'sparknet.oneshot': fake_oneshot,
        }
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(sys, 'argv', argv),
            mock.patch.object(probe, 'correctness_shapes', return_value=[(1, 8)]),
            mock.patch('builtins.print', side_effect=_capturing_print),
        ):
            probe.main()

        lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        return events, lines

    def test_roce_ar_comm_lookup_is_required_over_legacy_sparknet_ar_comm(self):
        with self.assertRaisesRegex(RuntimeError, 'oneshot collectives requested but unavailable'):
            self._run_probe(roce=True, attr_name='sparknet_ar_comm', benchmark=False)

        events, lines = self._run_probe(roce=True, attr_name='roce_ar_comm', benchmark=False)
        self.assertEqual(lines[-1]['passed'], True)
        self.assertIn('adapter.close', events)

    def test_roce_only_checks_graph_collectives_without_torch_gpu_fallback(self):
        events, lines = self._run_probe(roce_only=True, benchmark=False)
        self.assertTrue(lines[-1]['passed'])
        self.assertEqual(lines[-1]['communicator_policy'], 'roce-only')
        self.assertEqual(len(lines[-1]['checks']), 2)
        self.assertTrue(all(c['graph_replays'] == 4 for c in lines[-1]['checks']))
        self.assertIn('adapter.check_health', events)

    def test_large_roce_only_reduce_scatter_keeps_eager_checks_and_other_graphs(self):
        events, lines = self._run_probe(roce_only=True, eager_rs=True, benchmark=False)
        self.assertTrue(lines[-1]['passed'])
        for row in lines[-1]['checks']:
            self.assertTrue(row['eager'])
            self.assertEqual(row['graph_replays'], 4)
            self.assertEqual(row['graph_operations'], ['all_reduce', 'all_gather'])
            self.assertEqual(row['eager_only_operations'], ['reduce_scatter'])
        self.assertIn('adapter.check_health', events)

    def test_benchmark_wakes_proxies_outside_timed_window_and_cleans_up_once_before_passed(self):
        events, lines = self._run_probe(roce=True, attr_name='roce_ar_comm', benchmark=True)
        self.assertEqual(lines[-1]['passed'], True)
        self.assertEqual(len(lines[-1]['timings']), 6)
        self.assertNotIn('destroy_model_parallel', events)

        # Every cuda.synchronize wait must be immediately preceded by wake_proxies.
        sync_indices = [i for i, ev in enumerate(events) if ev == 'cuda.synchronize']
        self.assertGreater(len(sync_indices), 0)
        for idx in sync_indices:
            self.assertEqual(events[idx - 1], 'wake_proxies')

        # Every timed sample must wake proxies right BEFORE start.record() and
        # right BEFORE end.synchronize(), with zero wake_proxies inside the timed loop.
        start_indices = [i for i, ev in enumerate(events) if ev == 'start.record']
        self.assertEqual(len(start_indices), 30)  # 2 dtypes * 3 ops * 5 samples
        for s_idx in start_indices:
            self.assertEqual(events[s_idx - 2], 'barrier:tp_cpu_group')
            self.assertEqual(events[s_idx - 1], 'wake_proxies')
            self.assertEqual(events[s_idx + 1:s_idx + 17], ['graph.replay'] * 16)
            self.assertEqual(events[s_idx + 17], 'end.record')
            self.assertEqual(events[s_idx + 18], 'wake_proxies')
            self.assertEqual(events[s_idx + 19], 'end.synchronize')

        # Single teardown in exact order before emitting the final "passed": True receipt.
        tail = events[-5:]
        self.assertEqual(
            tail,
            [
                'adapter.check_health',
                'barrier:tp_cpu_group',
                'adapter.close',
                'destroy_distributed_environment',
                'print_passed',
            ],
        )

    def test_nccl_ring_skips_proxy_wake_and_prints_passed_after_cleanup(self):
        events, lines = self._run_probe(roce=False, benchmark=True)
        self.assertEqual(lines[-1]['passed'], True)
        self.assertEqual(lines[-1]['transport'], 'nccl-ring')
        self.assertNotIn('wake_proxies', events)
        self.assertNotIn('adapter.close', events)
        self.assertNotIn('destroy_model_parallel', events)
        self.assertEqual(
            events[-3:],
            [
                'barrier:tp_cpu_group',
                'destroy_distributed_environment',
                'print_passed',
            ],
        )


if __name__ == '__main__':
    unittest.main()
