#!/usr/bin/env python3
"""Model-free qualification of the actual vLLM TP communicator and CUDA graphs.

Run one rank per node using commands rendered by `spark topology probe`.
The surrounding container supplies a 600-second timeout and a 12 GiB limit (SparkNet RoCE runtime plus compilation).
This checks uniform TP collectives, not EP all-to-all or arbitrary send/recv.
Inputs are contiguous [rows, width] with whole 16-byte rows, like the model's
[tokens, hidden] activations: the TileLang rank-order fallback pads rows to the
world size and its padding must start and end on 16-byte packs, so scalar rows
are not a shape it serves. The checks go through the TP group, not the adapter.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import timedelta
import json
import os
import subprocess
from pathlib import Path


def rdma_error_counters():
    names = ('roce_adp_retrans', 'packet_seq_err', 'out_of_sequence', 'np_cnp_sent')
    counters = {}
    for device in Path('/sys/class/infiniband').iterdir():
        counters[device.name] = {name: int((device / 'ports/1/hw_counters' / name).read_text())
                                 for name in names}
    if not counters:
        raise RuntimeError('RDMA counter sampling requested but no devices visible')
    return counters


def port_counters():
    names = ('tx_bytes_phy', 'rx_bytes_phy', 'rx_out_of_buffer',
             'tx_vport_rdma_unicast_bytes', 'rx_vport_rdma_unicast_bytes')
    counters = {}
    for hca in Path('/sys/class/infiniband').iterdir():
        for netdev in (hca / 'device/net').iterdir():
            output = subprocess.check_output(['ethtool', '-S', netdev.name], text=True, timeout=10)
            values = {key.strip(): int(value.strip()) for line in output.splitlines()
                      if ':' in line for key, value in [line.split(':', 1)]
                      if value.strip().isdigit()}
            counters[netdev.name] = {name: values[name] for name in names}
    if not counters:
        raise RuntimeError('port counter sampling requested but no RDMA netdevs visible')
    return counters


def transport_identity(env) -> str:
    """Keep physical switched identity distinct from sparknet's direct kernel mode."""
    topology = env.get('SPARKNET_ROCE_TOPOLOGY')
    if not topology:
        raise ValueError('SPARKNET_ROCE_TOPOLOGY is required; retired NCCL transports are not supported')
    identity = env.get('SPARK_DEPLOYMENT_TRANSPORT')
    if identity is not None:
        expected = {'oneshot-switched': 'direct'}
        if identity not in expected or topology != expected[identity]:
            raise ValueError('deployment transport identity disagrees with one-shot topology')
        return identity
    return f'oneshot-{topology}'


def packed_shape(elements: int, itemsize: int) -> tuple[int, int]:
    """Preserve total payload, using model-width rows or single-pack rows.

    TileLang's rank-order all-reduce pads dimension 0 to the TP world size;
    columns.zero_ requires both the padding address and byte count aligned to
    16 bytes. Model activations are [tokens, hidden] with packed rows, not scalar
    rows. Prefer the DS4.1 hidden width (5120); exact byte-boundary fixtures use
    one pack per row instead, without rounding or multiplying their payload.
    """
    if itemsize not in (2, 4) or elements <= 0 or elements * itemsize % 16:
        raise ValueError('probe payload must contain positive whole 16-byte packs (BF16/FP32)')
    width = 5120 if elements % 5120 == 0 else 16 // itemsize
    return elements // width, width


def correctness_shapes(itemsize: int, limits=()) -> list[tuple[int, int]]:
    """Tiny packed rows, real hidden-width rows, and exact byte dispatch edges."""
    pack = 16 // itemsize
    lengths = {pack, 17 * pack, 1024, 2 * 1024 * 1024,
               5120, 17 * 5120, 205 * 5120}
    for limit in limits:
        lengths.update((limit + offset) // itemsize for offset in (-16, 0, 16)
                       if limit + offset > 0)
    shapes = set()
    for length in lengths:
        try:
            shapes.add(packed_shape(length, itemsize))
        except ValueError:
            continue
    return sorted(shapes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, choices=(2, 3, 4, 5, 6, 7, 8), required=True)
    parser.add_argument("--master-addr", required=True)
    parser.add_argument("--master-port", type=int, required=True)
    parser.add_argument("--benchmark", action="store_true",
                        help="after correctness, screen steady graph collective latency")
    parser.add_argument("--counter-samples", action="store_true",
                        help="record RDMA error deltas around each benchmark case")
    parser.add_argument("--port-samples", action="store_true",
                        help="sample physical NIC bytes and buffer drops around each timed case")
    parser.add_argument('--lengths', type=int, nargs='+', default=[5120,30720,245760,1048576])
    parser.add_argument('--numerics', action='store_true')
    args = parser.parse_args()
    # A full 4096-row, 5120-wide TP4 prefill has 5,242,880 elements
    # per shard (10 MiB BF16). Sixteen FP32 all-gather outputs at this
    # bound occupy 1.25 GiB; retain the runner's 12 GiB container limit.
    if any(n < 64 or n > 5242880 or n % 8 for n in args.lengths):
        parser.error('benchmark lengths must be aligned and between 64 and 5242880')
    if not 0 <= args.rank < args.world_size:
        parser.error("rank must be in the configured process group")

    import torch
    import torch.distributed as dist
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        get_tp_group,
        graph_capture,
        init_distributed_environment,
        initialize_model_parallel,
        set_custom_all_reduce,
    )

    # Check the deployment's identity before touching a device or opening a QP.
    deployment_transport = transport_identity(os.environ)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    # sparknet's one-shot and DirectMesh transports are configured via SPARKNET_ROCE_*.
    roce_topology = os.environ["SPARKNET_ROCE_TOPOLOGY"]
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=args.world_size, rank=args.rank, local_rank=0,
        distributed_init_method=f"tcp://{args.master_addr}:{args.master_port}",
        timeout=timedelta(seconds=90),
    )
    # Match upstream's standalone communicator tests: group creation reads
    # parallel_config even when no model is loaded.
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=args.world_size)
    group = get_tp_group()
    communicator = group.device_communicator
    adapter = getattr(communicator, "roce_ar_comm", None)
    if adapter is None or adapter.disabled:
        raise RuntimeError("oneshot collectives requested but unavailable; refusing a fallback-only pass")
    if roce_topology != "direct" and getattr(adapter._runtime, "topology", None) != roce_topology:
        raise RuntimeError(f"the image does not contain the requested {roce_topology} transport")
    nccl = getattr(communicator, "pynccl_comm", None)
    if nccl is not None and not getattr(nccl, "disabled", False):
        raise RuntimeError("PyNCCL communicator was unexpectedly initialized; SparkNet RoCE-only mode is required")

    def wake_transport() -> None:
        from sparknet.oneshot import wake_proxies

        wake_proxies()

    def synchronize() -> None:
        wake_transport()
        torch.cuda.synchronize()

    dispatch_setting = os.environ.get('SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES')
    if dispatch_setting is not None and (
            adapter._runtime.stats().get('dispatch_max_bytes') != int(dispatch_setting)):
        raise RuntimeError('image did not apply the requested independent dispatch limit')
    # Exercise the control collective paths on the CPU group without ever touching ProcessGroupNCCL.
    total = args.world_size * (args.world_size + 1) // 2
    cpu_control = torch.tensor([args.rank + 1], device="cpu", dtype=torch.float32)
    dist.all_reduce(cpu_control, group=group.cpu_group)
    torch.testing.assert_close(cpu_control, torch.full_like(cpu_control, total), rtol=0, atol=0)
    dist.broadcast(cpu_control, src=0, group=group.cpu_group)
    torch.testing.assert_close(cpu_control, torch.full_like(cpu_control, total), rtol=0, atol=0)

    checks = []
    before = adapter._runtime.stats()["ops_posted"] if adapter else 0
    # On a switched fabric every HCA in the pair must carry payload at least once:
    # a dead path is invisible in the summed counters but stalls an all-reduce.
    carried_hcas = set()
    custom_cases = 0
    rt = adapter._runtime
    max_coll = (
        int(adapter._max_collective_bytes())
        if hasattr(adapter, "_max_collective_bytes")
        else 64 * 1024 * 1024
    )
    ar_graph_max = int(getattr(rt, "dispatch_max_bytes", rt.max_size))
    ag_graph_max = int(rt.max_gather_bytes)
    rs_graph_max = min(int(getattr(rt, "_slot_bytes", rt.max_gather_bytes)), max_coll)
    for dtype in (torch.bfloat16, torch.float32):
        limits = (rt.max_size, rt.max_gather_bytes, ar_graph_max)
        for shape in correctness_shapes(dtype.itemsize, limits):
            length = shape[0] * shape[1]
            local_bytes = length * dtype.itemsize
            scattered_bytes = local_bytes * args.world_size
            pattern = (torch.arange(length, device=device) % 7).to(dtype).reshape(shape)
            local = pattern + args.rank + 1
            scattered = torch.cat([local + 8 * peer for peer in range(args.world_size)])

            def collect():
                return (group.all_reduce(local), group.all_gather(local, dim=0),
                        group.reduce_scatter(scattered, dim=0))

            def verify(outputs, increment=0):
                ar, ag, rs = outputs
                synchronize()
                if ar is not None:
                    torch.testing.assert_close(ar, pattern * args.world_size + total + increment * args.world_size,
                                               rtol=0, atol=0)
                if ag is not None:
                    torch.testing.assert_close(ag, torch.cat([pattern + peer + 1 + increment
                                                             for peer in range(args.world_size)]), rtol=0, atol=0)
                if rs is not None:
                    expected = pattern * args.world_size + total + (8 * args.rank + increment) * args.world_size
                    torch.testing.assert_close(rs, expected, rtol=0, atol=0)

            # Warm every size before capture so connection setup is outside it.
            verify(collect())
            graph_ar = local_bytes <= ar_graph_max
            graph_ag = local_bytes <= ag_graph_max and scattered_bytes <= max_coll
            graph_rs = scattered_bytes <= rs_graph_max
            graph_replays = 0
            if graph_ar or graph_ag or graph_rs:
                graph = torch.cuda.CUDAGraph()
                with graph_capture(device=device) as context:
                    with torch.cuda.graph(graph, stream=context.stream):
                        outputs = (
                            group.all_reduce(local) if graph_ar else None,
                            group.all_gather(local, dim=0) if graph_ag else None,
                            group.reduce_scatter(scattered, dim=0) if graph_rs else None,
                        )
                for step in range(1, 5):
                    local.add_(1)
                    scattered.add_(1)
                    graph.replay()
                    verify(outputs, step)
                graph_replays = 4
                del graph, outputs
            checks.append({"dtype": str(dtype), "elements_per_rank": length,
                           "eager": True, "graph_replays": graph_replays})
            del local, scattered, pattern

    numerical_checks = []
    if args.numerics:
        # Identical first 64 elements at every capacity; cancellation-sensitive
        # inputs distinguish floating reduction order from transport corruption.
        for dtype in (torch.bfloat16, torch.float32):
            base = torch.arange(64, dtype=torch.float32) % 8
            patterns = [
                (base + 1) * 16777216,
                (base + 1) / 16,
                -(base + 1) * 16777216,
                (base + 1) / 32,
                (base + 1) / 64,
                (base + 1) / 128,
                (base + 1) / 256,
                (base + 1) / 512,
            ]
            inputs = [v.to(dtype) for v in patterns[:args.world_size]]
            reference = inputs[0].float()
            for v in inputs[1:]: reference = reference + v.float()
            reference = reference.to(dtype)
            for length in args.lengths:
                local = inputs[args.rank].to(device).repeat((length+63)//64)[:length].contiguous().reshape(
                    packed_shape(length, dtype.itemsize))
                output = group.all_reduce(local)
                synchronize()
                observed = output.flatten()[:64].cpu()
                row = {'dtype':str(dtype), 'elements_per_rank':length,
                       'prefix_sha256':hashlib.sha256(observed.view(torch.uint8).numpy().tobytes()).hexdigest(),
                       'rank_order_fp32_prefix_sha256':hashlib.sha256(reference.view(torch.uint8).numpy().tobytes()).hexdigest(),
                       'mismatched_reference_elements':int((observed != reference).sum()),
                       'max_abs_reference_difference':float((observed.float()-reference.float()).abs().max())}
                numerical_checks.append(row)
                print(json.dumps({'rank':args.rank,'numerical_check':row}),flush=True)
                del local,output
    timings = []
    if args.benchmark:
        # A graph contains 16 independent calls, replayed 16 times per
        # sample. This amortizes Python launch overhead. Report every rank;
        # analysis takes the slowest rank per sample, then the median.
        for dtype in (torch.bfloat16, torch.float32):
            for length in args.lengths:
                local_bytes = length * dtype.itemsize
                scattered_bytes = local_bytes * args.world_size
                local = torch.full(packed_shape(length, dtype.itemsize), args.rank + 1,
                                   device=device, dtype=dtype)
                scattered = torch.cat([local + 8 * p for p in range(args.world_size)])
                operations = {
                    'all_reduce': (lambda: group.all_reduce(local), local_bytes <= ar_graph_max),
                    'all_gather': (lambda: group.all_gather(local, dim=0),
                                   local_bytes <= ag_graph_max and scattered_bytes <= max_coll),
                    'reduce_scatter': (lambda: group.reduce_scatter(scattered, dim=0),
                                       scattered_bytes <= rs_graph_max),
                }
                for name, (operation, graphable) in operations.items():
                    operation()
                    synchronize()
                    if graphable:
                        graph = torch.cuda.CUDAGraph()
                        with graph_capture(device=device) as context:
                            with torch.cuda.graph(graph, stream=context.stream):
                                outputs = [operation() for _ in range(16)]
                        for _ in range(4): graph.replay()
                        synchronize()
                    else:
                        graph = None
                        outputs = [operation() for _ in range(4)]
                        synchronize()
                    if args.counter_samples or args.port_samples:
                        dist.barrier(group=group.cpu_group)
                    counters_before = rdma_error_counters() if args.counter_samples else None
                    ports_before = port_counters() if args.port_samples else None
                    proxy_before = adapter._runtime.stats() if adapter and args.port_samples else None
                    samples = []
                    for _ in range(5):
                        dist.barrier(group=group.cpu_group)
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        wake_transport()
                        start.record()
                        if graph is not None:
                            for _ in range(16): graph.replay()
                            calls_timed = 256
                        else:
                            outputs = [operation() for _ in range(16)]
                            calls_timed = 16
                        end.record()
                        wake_transport()
                        end.synchronize()
                        samples.append(start.elapsed_time(end) * 1000 / calls_timed)
                    expected = (torch.full_like(local, total) if name == 'all_reduce'
                                else torch.cat([torch.full_like(local, p + 1) for p in range(args.world_size)])
                                if name == 'all_gather' else
                                torch.full_like(local, total + 8 * args.rank * args.world_size))
                    for output in outputs:
                        torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    row = {'dtype': str(dtype), 'elements_per_rank': length,
                           'operation': name, 'microseconds_per_call': samples,
                           'calls_per_graph': 16 if graph is not None else 0,
                           'replays_per_sample': 16}
                    if args.counter_samples or args.port_samples:
                        dist.barrier(group=group.cpu_group)
                    if counters_before is not None:
                        counters_after = rdma_error_counters()
                        row['rdma_error_deltas'] = {
                            dev: {key: value - counters_before[dev][key] for key, value in values.items()}
                            for dev, values in counters_after.items()}
                    if proxy_before is not None:
                        expected_custom = (name == 'all_reduce' and adapter.should_custom_ar(local)) or (
                            name == 'all_gather' and adapter.should_all_gather(local, 0))
                        row['expected_backend'] = 'oneshot' if expected_custom else 'direct_mesh'
                        proxy_after = adapter._runtime.stats()
                        row['proxy_sequence_window'] = {
                            'before': proxy_before['last_seq'], 'after': proxy_after['last_seq']}
                        row['proxy_payload_bytes'] = {h: after - before for h, after, before in zip(
                            proxy_after['hcas'], proxy_after['bytes_posted_per_hca'],
                            proxy_before['bytes_posted_per_hca'])}
                        if bool(sum(row['proxy_payload_bytes'].values())) != expected_custom:
                            raise RuntimeError(f'{name}: actual transport counters disagree with dispatch policy')
                        if expected_custom:
                            custom_cases += 1
                            carried_hcas.update(h for h, posted
                                                in row['proxy_payload_bytes'].items() if posted)
                    if ports_before is not None:
                        ports_after = port_counters()
                        row['port_deltas'] = {
                            dev: {key: value - ports_before[dev][key] for key, value in values.items()}
                            for dev, values in ports_after.items()}
                    if args.counter_samples or args.port_samples:
                        # No rank starts the next case while another rank
                        # is still reading its counters for this case.
                        dist.barrier(group=group.cpu_group)
                    timings.append(row)
                    print(json.dumps({'rank': args.rank, 'timing': row}), flush=True)
                    del graph, outputs
                del local, scattered

    if deployment_transport == "oneshot-switched" and custom_cases and adapter is not None:
        idle = [h for h in adapter._runtime.stats()['hcas'] if h not in carried_hcas]
        if idle:
            raise RuntimeError(f'the oneshot proxy never posted payload on {idle}; '
                               'every HCA in the switched pair must carry traffic')
    if adapter is not None:
        adapter.check_health()
        if adapter._runtime.stats()["ops_posted"] <= before:
            raise RuntimeError("no probe payload used the oneshot proxy")
        proxy_stats = adapter._runtime.stats()
    else:
        proxy_stats = None
    dist.barrier(group=group.cpu_group)
    if adapter is not None:
        adapter.close()
    destroy_distributed_environment()
    print(json.dumps({"rank": args.rank, "world_size": args.world_size,
                      "transport": deployment_transport,
                      "proxy": proxy_stats,
                      "passed": True, "checks": checks, "numerical_checks": numerical_checks, "timings": timings}), flush=True)


if __name__ == "__main__":
    main()
