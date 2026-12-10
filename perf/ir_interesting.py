"""ir_interesting.py <config.json> <module.bc>: the test of perf/ir_reduce.jl.

Exits with 0 if the module keeps the ptxas hazard. The NVPTX back-end of CUDA.jl compiles the module
to PTX with CUDA.jl's options, and ptxas compiles the PTX without a register cap and under each cap
from WINDOW below the kernel's register count to one below it. The module keeps the hazard if,
under some cap, perf/sm60_hazards.py reports an LDL on dependency barrier 5 in a slow-path
subroutine whose register the kernel reads, or writes with an instruction other than a local load,
before the LDL completes. Each module that keeps the hazard is logged, and the smallest one is kept.

ir_interesting.py --explain <config.json> <module.bc> <dir>: compiles the module under every cap of
the window, keeps the PTX, cubins, SASS and hazard reports in <dir>, and prints a table.

ir_interesting.py --cubin <nvdisasm> <file.cubin> <kernel substring>: checks a cubin, keeps its SASS
and hazard report next to it, and prints the hazards.

ir_interesting.py --sweep <config.json> <file.ptx> <dir>: compiles the PTX without a cap and under
every cap of the window, prints the caps at which a slow path borrows registers and those with
hazards, and keeps the files of the caps with hazards in <dir>."""
import ctypes, fcntl, json, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
HAZARD = re.compile(r"(RAW|WAW) on SB5: (\w+) (LDL\S*) (R\d+)[^>]*->\s+(\w+)\s+(?:@!?P\d\s+)?(\S+)")
ADDR = re.compile(r"/\*([0-9a-f]{4,})\*/")
LABEL = re.compile(r"^\s*([$\w][\w.$]*):\s*$")


class Options(ctypes.Structure):
    _fields_ = [("cpu", ctypes.c_char_p), ("ptx_major", ctypes.c_uint), ("ptx_minor", ctypes.c_uint),
                ("is_64bit", ctypes.c_int), ("opt_level", ctypes.c_int),
                ("fma_contraction", ctypes.c_int), ("verbose", ctypes.c_int)]


HANDLER = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def to_ptx(cfg, data):
    # the back-end needs the C++ runtime that Julia ships, and zlib
    for name in ("libgcc_s.so.1", "libstdc++.so.6"):
        path = os.path.join(cfg["julia_libdir"], name)
        if os.path.exists(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL(cfg["libz"], mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(cfg["libnvptx"])
    compile_ = lib.NVPTXCompile
    compile_.restype = ctypes.c_int
    compile_.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(Options), HANDLER,
                         ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    lib.NVPTXGetBufferStart.restype = ctypes.c_void_p
    lib.NVPTXGetBufferStart.argtypes = [ctypes.c_void_p]
    lib.NVPTXGetBufferSize.restype = ctypes.c_size_t
    lib.NVPTXGetBufferSize.argtypes = [ctypes.c_void_p]
    lib.NVPTXDisposeMemoryBuffer.argtypes = [ctypes.c_void_p]
    options = Options(cfg["cpu"].encode(), cfg["ptx_major"], cfg["ptx_minor"], cfg["is_64bit"],
                      cfg["opt_level"], cfg["fma_contraction"], cfg["verbose"])
    handler = HANDLER(lambda severity, message, context: None)
    buffer, message = ctypes.c_void_p(), ctypes.c_void_p()
    status = compile_(data, len(data), ctypes.byref(options), handler, None, ctypes.byref(buffer),
                      ctypes.byref(message))
    if status != 0:
        return None
    ptx = ctypes.string_at(lib.NVPTXGetBufferStart(buffer), lib.NVPTXGetBufferSize(buffer)).decode()
    lib.NVPTXDisposeMemoryBuffer(buffer)
    # the header rewrites of CUDA.jl's mcgen
    ptx = re.sub(r"(\.target .+), debug", r"\1", ptx)
    ptx = re.sub(r"\.version \S+", cfg["version_line"], ptx, count=1)
    return re.sub(r"\.target \S+", cfg["target_line"], ptx, count=1)


def with_cap(ptx, cap):
    ptx = re.sub(r"^\s*\.maxnreg\s+\d+[^\n]*\n", "", ptx, flags=re.M)
    if cap is None:
        return ptx
    return re.sub(r"(\.entry\s+[\w$]+\s*\([^)]*\))", lambda m: m.group(1) + f"\n.maxnreg {cap}", ptx, count=1)


def owners(sass):
    """{address: name of the function that holds it}"""
    out, current = {}, None
    for line in sass.split("\n"):
        code = re.sub(r"//.*", "", line)
        m = LABEL.match(code)
        if m and not code.strip().startswith("."):
            current = m.group(1)
            continue
        m = ADDR.search(code)
        if m:
            out[int(m.group(1), 16)] = current
    return out


def slow_path_locals(sass, owner):
    count = 0
    for line in sass.split("\n"):
        m = ADDR.search(line)
        if m and re.search(r"\b(LDL|STL)\b", line) and "slowpath" in (owner.get(int(m.group(1), 16)) or ""):
            count += 1
    return count


def slow_path_hazards(report, owner):
    lines = report.split("\n")
    stop = next((i for i, l in enumerate(lines) if l.startswith("hazards if")), len(lines))
    found = []
    for line in lines[:stop]:
        m = HAZARD.search(line)
        if not m:
            continue
        kind, source, use, consumer = m.group(1), int(m.group(2), 16), int(m.group(5), 16), m.group(6)
        # a memory load that writes the register completes after the local load, so its value stays
        if kind == "WAW" and (consumer.startswith(("LDL", "LDG", "LDS", "LDC", "LD.")) or consumer == "LD"):
            continue
        if "slowpath" in (owner.get(source) or "") and "slowpath" not in (owner.get(use) or ""):
            found.append(line.strip())
    return found


def compile_cap(cfg, work, ptx, cap, keep=None):
    """(registers, hazards, slow-path local accesses) of the kernel under `cap`, or None."""
    tag = "nocap" if cap is None else f"cap{cap}"
    base = os.path.join(work, tag)
    with open(base + ".ptx", "w") as f:
        f.write(with_cap(ptx, cap))
    try:
        r = subprocess.run([cfg["ptxas"], *cfg["ptxas_flags"], "--output-file", base + ".cubin", base + ".ptx"],
                           capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            return None
        log = r.stdout + r.stderr
        m = re.search(r"Compiling entry function[\s\S]*?Used (\d+) registers", log)
        regs = int(m.group(1)) if m else None
        sass = subprocess.run([cfg["nvdisasm"], "-c", "-g", base + ".cubin"], capture_output=True, text=True,
                              timeout=900).stdout
        with open(base + ".sass", "w") as f:
            f.write(sass)
        report = subprocess.run([sys.executable, os.path.join(HERE, "sm60_hazards.py"), base + ".cubin",
                                 base + ".sass", cfg["kernel"]], capture_output=True, text=True, timeout=900).stdout
    except subprocess.TimeoutExpired:
        return None
    owner = owners(sass)
    local = slow_path_locals(sass, owner)
    if keep:
        for ext, text in ((".sass", sass), (".hazards.txt", report)):
            with open(os.path.join(keep, tag + ext), "w") as f:
                f.write(text)
        for ext in (".ptx", ".cubin"):
            shutil.copy(base + ext, os.path.join(keep, tag + ext))
    return regs, slow_path_hazards(report, owner), local


def check_cubin(nvdisasm, cubin, kernel):
    base = cubin[: -len(".cubin")]
    sass = subprocess.run([nvdisasm, "-c", "-g", cubin], capture_output=True, text=True, timeout=900).stdout
    with open(base + ".sass", "w") as f:
        f.write(sass)
    report = subprocess.run([sys.executable, os.path.join(HERE, "sm60_hazards.py"), cubin, base + ".sass", kernel],
                            capture_output=True, text=True, timeout=900).stdout
    with open(base + ".hazards.txt", "w") as f:
        f.write(report)
    owner = owners(sass)
    return slow_path_hazards(report, owner), slow_path_locals(sass, owner)


def window(cfg, regs):
    caps = range(max(cfg["min_cap"], regs - cfg["window"]), regs)
    return sorted(caps, key=lambda c: (abs(c - (regs - 10)), c))


def record(cfg, data, line):
    with open(cfg["log"] + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        size_file = cfg["checkpoint"] + ".size"
        best = int(open(size_file).read()) if os.path.exists(size_file) else 1 << 62
        if len(data) < best:
            with open(cfg["checkpoint"] + ".tmp", "wb") as f:
                f.write(data)
            os.replace(cfg["checkpoint"] + ".tmp", cfg["checkpoint"])
            with open(size_file, "w") as f:
                f.write(str(len(data)))
        with open(cfg["log"], "a") as f:
            f.write(line + "\n")


def test(cfg, path):
    data = open(path, "rb").read()
    ptx = to_ptx(cfg, data)
    if ptx is None or cfg["kernel"] not in ptx:
        return 1
    work = tempfile.mkdtemp()
    try:
        base = compile_cap(cfg, work, ptx, None)
        if base is None or base[0] is None:
            return 1
        regs, hazards, _ = base
        hit = (None, hazards) if hazards else None
        if hit is None:
            with ThreadPoolExecutor(cfg["threads"]) as pool:
                futures = {pool.submit(compile_cap, cfg, work, ptx, cap): cap for cap in window(cfg, regs)}
                for future in as_completed(futures):
                    result = future.result()
                    if result and result[1]:
                        hit = (futures[future], result[1])
                        for other in futures:
                            other.cancel()
                        break
        if hit is None:
            return 1
        record(cfg, data, f"{len(data)} bytes of bitcode, {ptx.count(chr(10))} lines of PTX, "
                          f"{regs} registers; cap {hit[0]}: {hit[1][0]}")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def explain(cfg, path, keep):
    os.makedirs(keep, exist_ok=True)
    ptx = to_ptx(cfg, open(path, "rb").read())
    assert ptx is not None, "the NVPTX back-end failed"
    with open(os.path.join(keep, "module.ptx"), "w") as f:
        f.write(ptx)
    work = tempfile.mkdtemp()
    try:
        regs, hazards, local = compile_cap(cfg, work, ptx, None, keep)
        print(f"{os.path.basename(path)}: {ptx.count(chr(10))} lines of PTX, {regs} registers without a cap; "
              f"{local} slow-path local accesses; {len(hazards)} hazards")
        caps = sorted(window(cfg, regs))
        with ThreadPoolExecutor(cfg["threads"]) as pool:
            results = list(pool.map(lambda cap: compile_cap(cfg, work, ptx, cap, keep), caps))
        for cap, result in zip(caps, results):
            if result is None:
                print(f"  cap {cap}: ptxas failed")
                continue
            print(f"  cap {cap}: {result[0]} registers, {result[2]} slow-path local accesses, "
                  f"{len(result[1])} hazards{': ' + result[1][0] if result[1] else ''}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def compact(caps):
    runs, out = [], []
    for c in caps:
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return " ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) or "none"


def sweep(cfg, path, keep):
    ptx = open(path).read()
    work = tempfile.mkdtemp()
    try:
        base = compile_cap(cfg, work, ptx, None)
        if base is None or base[0] is None:
            print("ptxas failed")
            return
        regs = base[0]
        caps = sorted(window(cfg, regs))
        with ThreadPoolExecutor(cfg["threads"]) as pool:
            results = list(pool.map(lambda cap: compile_cap(cfg, work, ptx, cap), caps))
        borrowing = [c for c, r in zip(caps, results) if r and r[2] > 0]
        hits = ([(None, base[1][0])] if base[1] else []) + [(c, r[1][0]) for c, r in zip(caps, results) if r and r[1]]
        if hits:
            os.makedirs(keep, exist_ok=True)
            for cap, _ in hits:
                compile_cap(cfg, work, ptx, cap, keep)
        print(f"{regs} registers; borrowing at {compact(borrowing)}; hazards at "
              + ("; ".join(f"{'nocap' if c is None else c}: {h}" for c, h in hits) if hits else "none"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1] == "--explain":
        explain(json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "--sweep":
        sweep(json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "--cubin":
        if not os.path.exists(sys.argv[3]):
            print("no cubin")
            sys.exit(0)
        found, local = check_cubin(sys.argv[2], sys.argv[3], sys.argv[4])
        print(f"{len(found)} slow-path hazards, {local} slow-path local accesses" + (f"; first: {found[0]}" if found else ""))
    else:
        sys.exit(test(json.load(open(sys.argv[1])), sys.argv[2]))
