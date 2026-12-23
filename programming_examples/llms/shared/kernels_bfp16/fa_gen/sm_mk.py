"""sm_mk.py OUTDIR: two-pass layout of the generated softmax asm (run on the halo node, needs Peano):
pass 1 assembles with no padding and reads label addresses; then pad (one nop bundle at the asm start) aligns each
loop start to 16 B and grown body bundles (16-byte forms) make the body a multiple of 16 B ending in a 16-byte
bundle (R52, as Peano lays out its zero-overhead loops); pass 2 is checked, then OUTDIR/sm.ll is written."""
import json
import os
import subprocess
import sys

O = sys.argv[1]
os.makedirs(O, exist_ok=True)
G = os.path.dirname(os.path.abspath(__file__))
B = os.environ['PEANO_INSTALL_DIR'] + '/bin'


def asm(layout, tag):
    json.dump(layout, open(f'{O}/layout.json', 'w'))
    subprocess.run(f'python3 {G}/sm_gen.py --layout {O}/layout.json --asm {O}/{tag}.s', shell=True, check=True)
    subprocess.run(f'{B}/clang --target=aie2p-none-unknown-elf -c {O}/{tag}.s -o {O}/{tag}.o', shell=True, check=True)
    sym = {}
    for l in subprocess.run(f'{B}/llvm-nm {O}/{tag}.o', shell=True, capture_output=True, text=True).stdout.split('\n'):
        f = l.split()
        if len(f) == 3:
            sym[f[2]] = int(f[0], 16)
    return sym


def plan(sym, name):
    st = sym['.L%s_ls_0' % name] - sym[name]
    pad = (16 - st % 16) % 16
    bs = []
    prev = sym['.L%s_ls_0' % name]
    i = 1
    while 'SZ%s_b%d_0' % (name, i) in sym:
        bs.append(sym['SZ%s_b%d_0' % (name, i)] - prev)
        prev = sym['SZ%s_b%d_0' % (name, i)]
        i += 1
    tot = sum(bs[:-1]) + 16  # the last bundle is emitted as a 16-byte bundle
    need = (16 - tot % 16) % 16
    # pick body bundles whose growth (16 - size) sums to need (mod 16): small DP over the first ones
    reach = {0: []}
    for k, sz in enumerate(bs[:-1]):
        inc = 16 - sz
        if inc == 0:
            continue
        for r, path in list(reach.items()):
            r2 = (r + inc) % 16
            if r2 not in reach:
                reach[r2] = path + [k]
        if need in reach:
            break
    assert need in reach, (name, need, bs)
    return dict(pad=pad, grow=reach[need])


s1 = asm({}, 'p1')
lay = {n: plan(s1, n) for n in ('smax', 'smp', 'resc', 'zero', 'merge', 'cput', 'cget', 'mpush')}
s2 = asm(lay, 'p2')
for n in ('smax', 'smp', 'resc', 'zero', 'merge', 'cput', 'cget', 'mpush'):
    ls, le = s2['.L%s_ls_0' % n] - s2[n], s2['.L%s_le_0' % n] - s2[n]
    last = s2['SZ%s_b%d_0' % (n, len([k for k in s2 if k.startswith('SZ%s_b' % n)]))] - s2[n]
    print(f'{n}: pad {lay[n]["pad"]} grow {lay[n]["grow"]} loop start {ls} (mod 16 = {ls % 16}), last bundle at {le}, '
          f'body end {last} (mod 16 = {last % 16}), last bundle {last - le} B')
    assert ls % 16 == 0 and last % 16 == 0 and last - le == 16, n
subprocess.run(f'python3 {G}/sm_gen.py --sim --layout {O}/layout.json --obj-asm {O}/sm.s', shell=True, check=True)
print('wrote', f'{O}/sm.s')
