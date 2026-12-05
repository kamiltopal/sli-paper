"""Offline byte-integrity verification of Phase 27 private evidence index.
This checks archive/member digests, not independent forecasting reproduction.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, zipfile
from pathlib import Path, PurePosixPath
from collections import OrderedDict

def safe_name(name):
    q=PurePosixPath(name.replace('\\','/'))
    if q.is_absolute() or '..' in q.parts or ':' in name or not q.parts:
        raise ValueError('Unsafe locator: '+name)
    return q.as_posix()

class Reader:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.archives=OrderedDict()
    def __enter__(self): return self
    def __exit__(self, exc_type, exc, tb): self.close()
    def close(self):
        while self.archives:
            _, z=self.archives.popitem(last=False)
            z.close()
    def archive(self, locator):
        if locator in self.archives:
            self.archives.move_to_end(locator)
            return self.archives[locator]
        if '::' not in locator:
            p=(self.root/safe_name(locator)).resolve()
            if not p.is_relative_to(self.root): raise ValueError('Unsafe path')
            z=zipfile.ZipFile(p)
        else:
            z=zipfile.ZipFile(io.BytesIO(self.read(locator)))
        self.archives[locator]=z
        if len(self.archives)>8:
            _, old=self.archives.popitem(last=False)
            old.close()
        return z
    def read(self, locator):
        if '::' not in locator:
            p=(self.root/safe_name(locator)).resolve()
            if not p.is_relative_to(self.root): raise ValueError('Unsafe path')
            return p.read_bytes()
        parent,member=locator.rsplit('::',1); member=safe_name(member)
        z=self.archive(parent); matches=[n for n in z.namelist() if n.replace('\\','/')==member]
        if len(matches)!=1: raise ValueError('Missing/ambiguous member: '+locator)
        return z.read(matches[0])

def verify(root, index):
    known={}; errors=[]; n=0
    with Reader(root) as r, Path(index).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            n+=1; loc=row['locator']; expected=row['sha256']; size=int(row['bytes'])
            try:
                if loc in known: raise ValueError('Duplicate locator')
                b=r.read(loc); actual=hashlib.sha256(b).hexdigest()
                if len(b)!=size or actual!=expected: raise ValueError('Size or SHA256 mismatch')
                known[loc]=actual
            except Exception as e: errors.append((loc,str(e)))
    if not n: raise ValueError('Empty manifest')
    return n,known,errors

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive-dir',type=Path,required=True);p.add_argument('--index',type=Path,required=True);a=p.parse_args()
    n,good,errors=verify(a.archive_dir,a.index)
    for loc,error in errors: print('FAIL',loc,error)
    print(f'{len(good)}/{n} artifacts verified; {len(errors)} failures. Byte integrity only.')
    if errors: raise SystemExit(1)
if __name__=='__main__': main()
