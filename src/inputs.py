from pathlib import Path
import gzip,zipfile,urllib.request,shutil,hashlib
root=Path('data')
def fetch(name,url):
    d=root/name
    if not d.exists():
        p=d.with_suffix('.part')
        with urllib.request.urlopen(url,timeout=150) as src,p.open('wb') as f:
            if name.endswith('.nav'):src=gzip.GzipFile(fileobj=src)
            shutil.copyfileobj(src,f)
        p.rename(d)
for i,d in enumerate([137,141,138]):
    fetch(f'{i}.nav',f'https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2021/{d}/BRDM00DLR_S_2021{d}0000_01D_MN.rnx.gz')
    with zipfile.ZipFile(root/f'{i}GNSS.data') as z:
        for ch,s in [('A','splitter.'),('B','')]:
            member,=[n for n in z.namelist() if n.endswith('ublox.f9p.'+s+'obs')]
            (root/f'{i}{ch}.obs').write_bytes(z.read(member))
fetch('outdoor_1_sensors.zip','https://cns-data.aau.at/insane-dataset/outdoor_1_sensors.zip')
for line in (root/'additional.sha256').read_text().splitlines():
    digest,name=line.split()
    with (root/name).open('rb') as src:
        assert hashlib.file_digest(src,'sha256').hexdigest()==digest, name
