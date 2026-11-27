"""List the pickle GLOBAL references inside a torch .pt zip without unpickling anything (static scan)."""
import pickletools
import sys
import zipfile

for path in sys.argv[1:]:
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith('data.pkl')][0]
        data = z.read(name)
    globs, last_str = set(), []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'):
            last_str = (last_str + [arg])[-2:]
        elif op.name == 'STACK_GLOBAL':
            globs.add('.'.join(last_str))
        elif op.name == 'GLOBAL':
            globs.add(arg.replace(' ', '.'))
    print(path, sorted(globs))
