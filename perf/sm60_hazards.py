"""sm60_hazards.py <cubin> <sass> [kernel substring]: decode the control codes of an sm_60 (or other
Maxwell/Pascal) cubin and check its dependency barriers.

Every 32 bytes of a Maxwell/Pascal text section hold a 64-bit control word and three 64-bit
instructions. The control word has one 21-bit field per instruction (maxas layout): stall count
(bits 0-3), yield (4), write barrier (5-7, 7 = none), read barrier (8-10, 7 = none), wait mask
(11-16) and operand reuse flags (17-20).

Checks:
  * reuse flags decoded from the control words against the `.reuse` operands that nvdisasm prints;
  * a may-pending analysis of the barriers along every path of the kernel, with calls followed per
    call site and SSY/SYNC and PBK/BRK followed through their stacks. An instruction that sets a
    write barrier leaves its destination registers pending until a wait on that barrier, and one
    that sets a read barrier leaves its source registers pending. `DEPBAR.LE SBk, N` keeps only the
    N most recent operations of barrier k pending, which assumes that they complete in issue order.
    Reports every read or write of a pending destination register (RAW/WAW) and every write of a
    pending source register (WAR).
  * the operations that each DEPBAR.LE counts, by opcode, since a count over operations that can
    complete out of order would release registers too early.
"""
import re, struct, sys
from collections import defaultdict


def elf_sections(path):
    data = open(path, "rb").read()
    assert data[:4] == b"\x7fELF" and data[4] == 2, "not a 64-bit ELF file"
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)]
    strtab = headers[shstrndx][4]
    name = lambda o: data[strtab + o : data.index(b"\0", strtab + o)].decode()
    return {name(h[0]): data[h[4] : h[4] + h[5]] for h in headers}


def controls(text):
    out = {}
    for b in range(0, len(text) - 31, 32):
        ctrl = struct.unpack_from("<Q", text, b)[0]
        for i in range(3):
            k = (ctrl >> (21 * i)) & 0x1FFFFF
            out[b + 8 + 8 * i] = dict(
                stall=k & 0xF, yld=(k >> 4) & 1, wb=(k >> 5) & 7, rb=(k >> 8) & 7,
                wait=(k >> 11) & 0x3F, reuse=(k >> 17) & 0xF,
                enc=struct.unpack_from("<Q", text, b + 8 + 8 * i)[0],
            )
    return out


ADDR = re.compile(r"/\*([0-9a-f]{4,})\*/")
LABEL = re.compile(r"^\s*([.$\w][\w.$]*):\s*$")


def parse_sass(path, kernel):
    """{address: text}, {label: address}, and the function entry labels, for the section of `kernel`."""
    insts, labels, functions, pending, inside = {}, {}, [], [], False
    pairs = set()
    for line in open(path):
        if line.startswith("//---------------------"):
            inside = ".text." in line and kernel in line
            continue
        if not inside:
            continue
        line = re.sub(r"//.*", "", line)
        m = LABEL.match(line)
        if m and not line.strip().startswith("."):
            functions.append(m.group(1))
        if m:
            pending.append(m.group(1))
            continue
        m = ADDR.search(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        text = line[m.end() :]
        if text.lstrip().startswith("{"):
            pairs.add(addr)
        text = re.sub(r"\(\*.*?\*\)", "", text)
        text = text.replace("{", " ").replace("}", " ").replace(";", " ").strip()
        insts[addr] = text
        for label in pending:
            labels[label] = addr
        pending = []
    return insts, labels, functions, pairs


REG = re.compile(r"(?<![\w.])(!?)(R\d+|RZ|P[0-6]|PT|PR)(?![\w])")
NO_DEST = {
    "ST", "STG", "STL", "STS", "RED", "BRA", "BRK", "SYNC", "SSY", "PBK", "PCNT", "CONT", "CAL",
    "JCAL", "JMX", "PRET", "RET", "EXIT", "BPT", "BAR", "MEMBAR", "DEPBAR", "NOP", "KIL", "CCTL",
    "CCTLL", "BRX", "PEXIT", "PLONGJMP", "LONGJMP", "SAM", "RAM", "SETCRSPTR", "SETLMEMBASE",
}
MEMORY = {"LD", "LDG", "LDL", "LDS", "LDC", "ST", "STG", "STL", "STS", "ATOM", "ATOMS", "RED"}
WIDE = re.compile(r"^[FSU]64$")


def split_operands(rest):
    out, depth, cur = [], 0, ""
    for ch in rest:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def expand(name, width):
    if name.startswith("R") and name != "RZ":
        n = int(name[1:])
        return [f"R{n + i}" for i in range(width)]
    if name == "PR":
        return [f"P{i}" for i in range(7)]
    if name in ("RZ", "PT"):
        return []
    return [name]


def operand_regs(op, width):
    """Registers that an operand reads, with `width` consecutive registers for a register operand
    and for the base register of a memory address."""
    regs = []
    for m in REG.finditer(op):
        regs += expand(m.group(2), width)
    return regs


def semantics(text):
    """opcode, modifiers, guard predicate, destination registers, source registers, and the
    registers whose operand carries `.reuse`, as (operand index, register)."""
    guard = None
    m = re.match(r"^@!?(P[0-6]|PT)\s+(.*)$", text)
    if m:
        guard, text = m.group(1), m.group(2)
    parts = text.split(None, 1)
    op, rest = parts[0], (parts[1] if len(parts) > 1 else "")
    base, *mods = op.split(".")
    ops = split_operands(rest)
    types = [x for x in mods if re.match(r"^[FSU](8|16|32|64)$", x)]
    reuse = [(i, REG.search(o).group(2)) for i, o in enumerate(ops) if ".reuse" in o and REG.search(o)]
    ops = [o.replace(".reuse", "") for o in ops]
    double = base in ("DADD", "DMUL", "DFMA", "DMNMX", "DSET", "DSETP")
    data_width = 4 if "128" in mods else 2 if "64" in mods else 1
    if base in NO_DEST:
        ndest = 0
    elif base.endswith("SETP") or base == "SHFL" or (ops and re.match(r"^!?P[0-6T]$", ops[0]) and base in ("LOP", "LOP3", "IADD", "IADD3", "ISCADD", "LEA", "SHF")):
        ndest = 2
    else:
        ndest = 1
    dests, srcs = [], []
    for i, o in enumerate(ops):
        if i < ndest:
            if base in ("DADD", "DMUL", "DFMA", "DMNMX"):
                width = 2
            elif base in ("F2F", "I2F", "F2I", "I2I") and types and WIDE.match(types[0]):
                width = 2
            elif base in MEMORY:
                width = data_width
            else:
                width = 1
            dests += [r for m in REG.finditer(o) for r in expand(m.group(2), width)] if not o.startswith("[") else []
            # A destination operand can also carry an address, as in `ATOM R0, [R2]`; none does here.
            continue
        if o.startswith("[") or "[" in o:
            # Memory address: [Rn+imm] or c[bank][Rn+imm]; .E addresses are 64-bit.
            awidth = 2 if (base in ("LD", "LDG", "ST", "STG", "ATOM", "RED") and "E" in mods) else 1
            srcs += operand_regs(o, awidth)
            continue
        if double:
            width = 2
        elif base in ("F2F", "I2F", "F2I", "I2I") and len(types) > 1 and WIDE.match(types[1]):
            width = 2
        elif base in ("ST", "STG", "STL", "STS", "ATOM", "ATOMS", "RED"):
            width = data_width
        else:
            width = 1
        srcs += operand_regs(o, width)
    if guard and guard != "PT":
        srcs.append(guard)
    return dict(base=base, mods=mods, guard=guard, dests=dests, srcs=srcs, reuse=reuse, ops=ops)


def target(text):
    m = re.search(r"`\(([^)]*)\)", text)
    return m.group(1) if m else None


def analyze(cubin, sass, kernel):
    sections = elf_sections(cubin)
    name = next(s for s in sections if s.startswith(".text.") and kernel in s)
    ctl = controls(sections[name])
    insts, labels, functions, pairs = parse_sass(sass, kernel)
    assert insts, f"no instructions for {kernel} in {sass}"
    addrs = sorted(insts)
    nxt = {a: b for a, b in zip(addrs, addrs[1:])}
    sem = {a: semantics(t) for a, t in insts.items()}

    # Reuse flags: nvdisasm's `.reuse` operands against the decoded bits.
    reuse_mismatch = 0
    for a in addrs:
        n_text = len(sem[a]["reuse"])
        n_bits = bin(ctl[a]["reuse"]).count("1")
        if n_text != n_bits:
            reuse_mismatch += 1
            if reuse_mismatch <= 5:
                print(f"  reuse mismatch at {a:04x}: text {n_text}, bits {ctl[a]['reuse']:04b}: {insts[a]}")
    print(f"reuse flags: {len(addrs)} instructions, {reuse_mismatch} mismatches")
    # Dual issue: nvdisasm braces the pairs, which the control codes encode.
    for label, group in (("first of a braced pair", pairs), ("other", set(addrs) - pairs)):
        hist = defaultdict(int)
        for a in group:
            hist[(ctl[a]["stall"], ctl[a]["yld"])] += 1
        print(f"(stall, yield) of {label} instructions:", dict(sorted(hist.items())))

    # Expanded graph: node = (call stack, CRS stack, address).
    entry = (tuple(), tuple(), addrs[0])
    returns_of = {}

    def successors(node):
        calls, crs, a = node
        s, text = sem[a], insts[a]
        base, guard = s["base"], s["guard"]
        out = []
        fall = nxt.get(a)

        def go(addr, crs_):
            # Reaching the target of the innermost SSY or PBK token pops it.
            while crs_ and crs_[-1][1] == addr and crs_[-1][0] in ("S", "B"):
                crs_ = crs_[:-1]
            out.append((calls, crs_, addr))

        conditional = guard is not None and guard != "PT"
        if base == "BRA":
            go(labels[target(text)], crs)
            if conditional and fall is not None:
                go(fall, crs)
        elif base in ("SSY", "PBK", "PCNT"):
            kind = {"SSY": "S", "PBK": "B", "PCNT": "C"}[base]
            go(fall, crs + ((kind, labels[target(text)]),))
        elif base in ("SYNC", "BRK", "CONT"):
            kind = {"SYNC": "S", "BRK": "B", "CONT": "C"}[base]
            idx = max((i for i, e in enumerate(crs) if e[0] == kind), default=None)
            if idx is not None:
                go(crs[idx][1], crs[:idx] if kind != "C" else crs[: idx + 1])
            if (conditional or idx is None) and fall is not None:
                go(fall, crs)
        elif base == "CAL":
            callee = labels[target(text)]
            out.append((calls + ((fall, crs),), tuple(), callee))
        elif base == "PRET":
            go(fall, crs + (("R", labels[target(text)]),))
        elif base == "JMX":
            # Indirect call (vprintf): continue at the return point pushed by PRET.
            idx = max((i for i, e in enumerate(crs) if e[0] == "R"), default=None)
            if idx is not None:
                go(crs[idx][1], crs[:idx])
        elif base == "RET":
            if calls:
                ret, saved = calls[-1]
                out.append((calls[:-1], saved, ret))
            if conditional and fall is not None:
                go(fall, crs)
        elif base in ("EXIT", "BPT"):
            if conditional and fall is not None:
                go(fall, crs)
        elif fall is not None:
            go(fall, crs)
        return out

    CAP = 16

    def transfer(node, state, report, strict=False):
        a = node[2]
        s, c = sem[a], ctl[a]
        st = {b: dict(v) for b, v in state.items()}
        predicated = s["guard"] is not None and s["guard"] != "PT"
        # In strict mode, the waits of a predicated instruction may not happen.
        waits = not (strict and predicated)
        for b in range(6):
            if waits and c["wait"] >> b & 1:
                st.pop(b, None)
        if s["base"] == "DEPBAR" and waits:
            m = re.search(r"SB(\d),\s*(0x[0-9a-f]+|\d+)", insts[a])
            if m:
                b, n = int(m.group(1)), int(m.group(2), 0)
                if report is not None:
                    report["depbar"].append((a, b, n, tuple(sorted(st.get(b, {}).items(), key=lambda e: e[1]))))
                st[b] = {e: d for e, d in st.get(b, {}).items() if d < n}
            for extra in re.findall(r"\{([0-9,]+)\}", insts[a]):
                for b in map(int, extra.split(",")):
                    st.pop(b, None)
        reads, writes = set(s["srcs"]), set(s["dests"])
        if report is not None:
            for b, entries in st.items():
                for (prod, kind, regs), d in entries.items():
                    if kind == "w":
                        hit = regs & (reads | writes)
                        if hit:
                            report["hazards"].add(("RAW" if regs & reads else "WAW", prod, a, b, tuple(sorted(hit))))
                    elif regs & writes:
                        report["hazards"].add(("WAR", prod, a, b, tuple(sorted(regs & writes))))
        for b, kind, regs in ((c["wb"], "w", writes), (c["rb"], "r", reads)):
            if b == 7:
                continue
            old = st.get(b, {})
            moved = old if predicated else {e: min(d + 1, CAP) for e, d in old.items()}
            moved = dict(moved)
            key = (a, kind, frozenset(regs))
            moved[key] = 0
            st[b] = moved
        return st

    def freeze(st):
        return frozenset((b, e, d) for b, v in st.items() for e, d in v.items())

    def thaw(fz):
        st = defaultdict(dict)
        for b, e, d in fz:
            st[b][e] = min(d, st[b].get(e, CAP))
        return dict(st)

    def join(x, y):
        st = thaw(x)
        for b, e, d in y:
            st.setdefault(b, {})
            st[b][e] = min(d, st[b].get(e, CAP))
        return freeze(st)

    def fixpoint(strict):
        state_in = {entry: frozenset()}
        work = [entry]
        while work:
            node = work.pop()
            out = freeze(transfer(node, thaw(state_in[node]), None, strict))
            for succ in successors(node):
                old = state_in.get(succ)
                new = out if old is None else join(old, out)
                if new != old:
                    state_in[succ] = new
                    work.append(succ)
        report = dict(hazards=set(), depbar=[])
        for node, st in state_in.items():
            transfer(node, thaw(st), report, strict)
        return state_in, report

    state_in, report = fixpoint(False)
    print(f"nodes: {len(state_in)} (instructions {len(addrs)}, reached {len({n[2] for n in state_in})})")

    def show(hazards):
        for kind, prod, cons, b, regs in sorted(hazards, key=lambda h: (h[2], h[1])):
            print(f"  {kind} on SB{b}: {prod:04x} {insts[prod]}  ->  {cons:04x} {insts[cons]}  [{', '.join(regs)}]")

    print(f"hazards: {len(report['hazards'])}")
    show(report["hazards"])
    strict_hazards = fixpoint(True)[1]["hazards"] - report["hazards"]
    print(f"hazards if the waits of predicated instructions do not happen: {len(strict_hazards)} more")
    show(strict_hazards)
    counted = defaultdict(lambda: defaultdict(int))
    for a, b, n, entries in report["depbar"]:
        ops = tuple(sorted({sem[e[0]]["base"] + ("." + ".".join(sem[e[0]]["mods"]) if sem[e[0]]["mods"] else "") for e, d in entries}))
        counted[(a, b, n)][ops] += 1
    print("DEPBAR.LE operations counted (pending before the wait):")
    for (a, b, n), groups in sorted(counted.items()):
        for ops, k in groups.items():
            print(f"  {a:04x} SB{b} <= {n}: {', '.join(ops) or '-'}")

    # Fixed-latency producers (no write barrier): the fewest stall cycles between a producer and
    # an instruction that reads its result, along any path.
    preds = defaultdict(set)
    for node in state_in:
        for succ in successors(node):
            preds[succ].add(node)
    WINDOW = 40
    nearest = {}
    for j in state_in:
        for r in set(sem[j[2]]["srcs"]):
            best = {}
            frontier = [(p, ctl[p[2]]["stall"]) for p in preds[j]]
            while frontier:
                node, dist = frontier.pop()
                if dist > WINDOW or best.get(node, WINDOW + 1) <= dist:
                    continue
                best[node] = dist
                if r in sem[node[2]]["dests"]:
                    key = (node[2], j[2], r)
                    nearest[key] = min(dist, nearest.get(key, WINDOW + 1))
                    continue
                frontier += [(p, dist + ctl[p[2]]["stall"]) for p in preds[node]]
    by_op = defaultdict(list)
    for (p, c, r), dist in nearest.items():
        if ctl[p]["wb"] == 7:
            by_op[sem[p]["base"] + (" (P)" if r.startswith("P") else "")].append((dist, p, c, r))
    print("fixed-latency producers: fewest stall cycles to a reader (pairs at that distance):")
    for op, rows in sorted(by_op.items()):
        low = min(rows)[0]
        hist = defaultdict(int)
        for row in rows:
            hist[row[0]] += 1
        print(f"  {op:10s} min {low:2d} ({hist[low]} pairs)  distances {dict(sorted(hist.items())[:6])}")
    report["nearest"] = nearest

    # A barrier becomes active one clock after the instruction that sets it, so a wait needs at
    # least 2 stall cycles after the most recent setter of that barrier.
    early = {}
    for j in state_in:
        mask = ctl[j[2]]["wait"]
        for b in range(6):
            if not mask >> b & 1:
                continue
            best = {}
            frontier = [(p, ctl[p[2]]["stall"]) for p in preds[j]]
            while frontier:
                node, dist = frontier.pop()
                if dist > 8 or best.get(node, 9) <= dist:
                    continue
                best[node] = dist
                c = ctl[node[2]]
                if b in (c["wb"], c["rb"]):
                    key = (node[2], j[2], b)
                    early[key] = min(dist, early.get(key, 9))
                    continue
                frontier += [(p, dist + ctl[p[2]]["stall"]) for p in preds[node]]
    hist = defaultdict(int)
    for dist in early.values():
        hist[dist] += 1
    print("stall cycles from the most recent setter of a barrier to a wait on it:", dict(sorted(hist.items())))
    for (p, j, b), dist in sorted(early.items()):
        if dist < 2:
            print(f"  SB{b} set at {p:04x} {insts[p]}, waited {dist} cycles later at {j:04x} {insts[j]}")
    report["early"] = early
    report["successors"] = successors
    report["state_in"] = state_in
    return report, ctl, sem, insts


if __name__ == "__main__":
    analyze(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "set_updraft")
