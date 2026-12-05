import csv,hashlib,io,tempfile,unittest,zipfile
from pathlib import Path
from scripts.asoc_phase27_verify_evidence import verify, safe_name, Reader
from unittest.mock import patch
class TestVerify(unittest.TestCase):
    def test_nested_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); nested=io.BytesIO()
            with zipfile.ZipFile(nested,'w') as z:z.writestr('a\\b.txt',b'example')
            with zipfile.ZipFile(p/'outer.zip','w') as z:z.writestr('inner.zip',nested.getvalue())
            loc='outer.zip::inner.zip::a/b.txt'; m=p/'manifest.csv'
            with m.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['locator','bytes','sha256']);w.writerow([loc,7,hashlib.sha256(b'example').hexdigest()])
            self.assertEqual(verify(p,m)[2],[])
            with zipfile.ZipFile(p/'outer.zip','w') as z:z.writestr('inner.zip',b'bad')
            self.assertEqual(len(verify(p,m)[2]),1)
    def test_close_on_success_and_error(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); m=p/'manifest.csv'
            with zipfile.ZipFile(p/'outer.zip','w') as z:z.writestr('a.txt',b'x')
            opened=[]; original=zipfile.ZipFile
            def tracked(*args,**kwargs):
                z=original(*args,**kwargs); opened.append(z); return z
            with patch('scripts.asoc_phase27_verify_evidence.zipfile.ZipFile',side_effect=tracked):
                m.write_text('locator,bytes,sha256\nouter.zip::a.txt,1,'+hashlib.sha256(b'x').hexdigest()+'\n')
                self.assertEqual(verify(p,m)[2],[])
                self.assertTrue(opened and all(z.fp is None for z in opened))
                m.write_text('locator,bytes,sha256\nouter.zip::missing,1,bad\n')
                self.assertEqual(len(verify(p,m)[2]),1)
                self.assertTrue(all(z.fp is None for z in opened))
                m.write_text('locator,bytes,sha256\nouter.zip::a.txt,1,bad\nouter.zip::a.txt,invalid,bad\n')
                with self.assertRaises(ValueError):verify(p,m)
                self.assertTrue(all(z.fp is None for z in opened))
    def test_cache_eviction_closes_archive(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for i in range(9):
                with zipfile.ZipFile(p/f'{i}.zip','w') as z:z.writestr('a.txt',b'x')
            with Reader(p) as r:
                first=r.archive('0.zip')
                for i in range(1,9):r.archive(f'{i}.zip')
                self.assertIsNone(first.fp)
                remaining=list(r.archives.values())
            self.assertTrue(all(z.fp is None for z in remaining))
    def test_unsafe(self):
        for x in ['../x','a/../../x','C:/x','/x']:
            with self.assertRaises(ValueError):safe_name(x)
    def test_empty(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'m.csv';p.write_text('locator,bytes,sha256\n')
            with self.assertRaises(ValueError):verify(p.parent,p)
if __name__=='__main__':unittest.main()
