"""Download the nine research files from the original UrbanNav share links.
Use an empty directory and keep the data with this script. About 1.07 GB."""
from pathlib import Path
import csv,hashlib,shutil,urllib.request,zipfile
root=Path(__file__).resolve().parent
def get_hash(f):
    with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
for x in csv.DictReader((root/'sources.csv').open(encoding='utf-8-sig')):
    dst=root/x['file']
    if not dst.exists():
        tmp=dst.with_suffix('.partial')
        with urllib.request.urlopen(x['url'],timeout=120) as src,tmp.open('wb') as f:
            shutil.copyfileobj(src,f)
        if x['member']:
            with zipfile.ZipFile(tmp) as z:
                assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['member_sha256']
                assert hashlib.sha256(z.read(x['other'])).hexdigest()==x['other_sha256']
        else:
            assert get_hash(tmp)==x['sha256'], 'Version changed: '+x['file']
        tmp.rename(dst)
    if get_hash(dst)!=x['sha256']:
        if not x['member']: raise RuntimeError('Version changed: '+x['file'])
        with zipfile.ZipFile(dst) as z:
            for k,h in [('member','member_sha256'),('other','other_sha256')]:
                if hashlib.sha256(z.read(x[k])).hexdigest()!=x[h]:raise RuntimeError('Receiver log changed')
        print('Repacked container. Both input logs verified:',dst.name)
    else:print('Verified:',dst.name)
