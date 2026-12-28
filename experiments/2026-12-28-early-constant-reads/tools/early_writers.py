"""early_writers.py launches OUT.json TEST...   runs kernel tests and writes down, for each pair of launches that may overlap, the buffers the first one
                                             stores to and the second one is given
early_writers.py join LAUNCHES.json EARLY.json CACHE   which of those buffers the very same build of the second kernel reads before its wait

EARLY.json is from early_reads.py over the TileLang cache of that test run. A build is known by the hash of its source.
"""
import glob, hashlib, json, os, sys


def digest(source):
    return hashlib.sha256(source.strip().encode()).hexdigest()


if sys.argv[1] == "launches":
    import pytest

    class Dump:
        def pytest_sessionfinish(self, session, exitstatus):
            from tests.kernels.deepseek_v41_pdl_launches import constant_and_written
            from tests.kernels.deepseek_v41_pdl_sources import _launches as launches

            stores, out = {}, []
            for (reader, name, param), (writer, its_name, buffer) in sorted(launches.shared):
                if (writer, its_name) not in stores:
                    kernel, found = launches.kernels[writer]
                    names = next(names for n, _, names, _ in found if n == its_name)
                    stores[writer, its_name] = constant_and_written(kernel._get_ptx(verbose=False), its_name, names)[1]
                if stores[writer, its_name] & {buffer, "?"}:
                    out.append([digest(launches.kernels[reader][0].get_kernel_source()), name, param, its_name, buffer])
            json.dump(out, open(sys.argv[2], "w"))

    sys.exit(pytest.main(["-q", "-p", "tests.kernels.deepseek_v41_pdl_sources", "-p", "no:cacheprovider", "--show-capture=no", "-W", "ignore", *sys.argv[3:]], plugins=[Dump()]))

launches, early, cache = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), sys.argv[4]
builds = {}
for row in early:
    for path in glob.glob(f"{cache}/**/{os.path.basename(os.path.dirname(row['path'] + '/x'))}*/device_kernel.cu", recursive=True):
        builds[digest(open(path).read())] = row["kernels"]
known, hits = 0, set()
for source, name, param, writer, buffer in launches:
    kernel = builds.get(source, {}).get(name)
    if kernel is None:
        continue
    known += 1
    for address, text, params in kernel["early"]:
        if param in params or not params and "LDG" in text:
            hits.add((name, param, writer, text.split()[0], tuple(params), len(kernel["early"])))
print(f"{len(launches)} buffers written by the kernel launched just before, {known} of them given to a build in {sys.argv[3]}; read before the wait:")
print(*sorted(hits), sep="\n") if hits else print("none")
