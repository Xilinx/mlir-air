"""itin.py: AIE2P instruction timing read straight from AMD's TableGen files (cleanroom/amd/), so every timing rule
the softmax generator uses has a source line (RULES.md R44).

itin(defname) -> dict(name, line, ops={operand: cycle}, byp={operand: bypass class}, stages=[(unit, offset)],
mem=MemoryCycles or None, slot=slot class from the def's base class)
Convention (RULES.md header): an op issued at T reads an operand of cycle u at T+u-1; a def of cycle d is visible at T+d.
Stages: LLVM InstrStage(cycles, units, timeinc): SimpleCycle<U> = U for 1 cycle, advance 1; PrefixCycle<U> = U for
1 cycle, advance 0; EmptyCycles<n> = advance n; AvoidPartWordStore = reserved marker, advance 0 (not a unit we model).
"""
import os
import re

AMD = os.environ.get('AIE2P_TD_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'amd')
_cache = {}


def _load():
    if 'ii' in _cache:
        return
    ii = open(os.path.join(AMD, 'AIE2PGenInstrInfo.td')).read().split('\n')
    sc = open(os.path.join(AMD, 'AIE2PGenSchedule.td')).read().split('\n')
    defs = {}
    cur_it = None
    for i, l in enumerate(ii):
        m = re.match(r'let Itinerary = (II_\w+)\b', l)
        if m:
            cur_it = (m.group(1), i)
            continue
        m = re.match(r'def (\w+) : (AIE2P_inst_(\w+?)_instr\d+)', l)
        if m:
            it = cur_it[0] if cur_it else None  # the let ... in block right before this def (may span lines)
            cur_it = None
            defs[m.group(1)] = (it, i + 1, m.group(3))
    itd = {}
    for i, l in enumerate(sc):
        m = re.match(r'\s*(?:Mem)?InstrItinData<(II_\w+),', l)
        if m and m.group(1) not in itd:
            itd[m.group(1)] = (l, i + 1)
    _cache['ii'], _cache['it'] = defs, itd


def _stages(txt):
    out, t = [], 0
    for tok in re.findall(r'(SimpleCycle|PrefixCycle|EmptyCycles)<(\w+)>|(AvoidPartWordStore)', txt):
        kind, arg, apws = tok
        if apws:
            continue
        if kind == 'EmptyCycles':
            t += int(arg)
        elif kind == 'SimpleCycle':
            out.append((arg, t))
            t += 1
        elif kind == 'PrefixCycle':
            out.append((arg, t))
    return out


def itin(defname):
    _load()
    if defname in _cache:
        return _cache[defname]
    it, dline, slot = _cache['ii'][defname]
    assert it, defname
    line, sline = _cache['it'][it]
    body = line[line.index(',') + 1:]
    # [stages], [operand cycles], [bypass]?, MemoryCycles?
    lists = re.findall(r'\[([^\[\]]*)\]', body)
    stages = _stages(lists[0])
    ops = {n: int(c) for n, c in re.findall(r'/\*(\w+)\*/(\d+)', lists[1])}
    byp = {}
    if len(lists) > 2 and 'Bypass' in lists[2]:
        byp = dict(re.findall(r'/\*(\w+)\*/(\w+)', lists[2]))
    mm = re.search(r'MemoryCycles<\[(\d+)\]>', body)
    r = dict(name=it, line=sline, defline=dline, ops=ops, byp=byp, stages=stages,
             mem=int(mm.group(1)) if mm else None, slot=slot)
    _cache[defname] = r
    return r


if __name__ == '__main__':
    import sys
    for d in sys.argv[1:]:
        print(d, itin(d))
