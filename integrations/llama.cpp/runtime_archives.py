"""Split verified server binaries and notices from the old all-in-one downloads."""
from pathlib import Path
import sys,tarfile,gzip,zipfile,hashlib
files=Path(sys.argv[1])
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for system,orig,expected in [
    ("Windows","LPTune-Qwen4-35b-Efficient-llama-windows-sm120.zip","6275ba40d727f83e4bdd86e529dae379e8ab9e834009196a040c777f951da495"),
    ("Linux","LPTune-Qwen4-35b-Efficient-llama-linux-sm89.tar.gz","4f2ff9ca62ad9b773ff7e667284d3e4f8ffbae0f0568157db6396c060455e03c")
]:
    f=files/orig
    assert sha(f)==expected,(f,sha(f))
    exe="llama-server.exe" if system=="Windows" else "llama-server"
    def include(n):
        n=n.split('/',1)[-1]
        return n==exe or n.startswith('notices/')
    def name(n):
        x=n.split('/',1)[1]
        assert '..' not in x and '\\' not in x and ':' not in x and not x.startswith('/')
        return 'lptune-runtime/'+x
    dest=out/orig.replace('LPTune-Qwen4-35b-Efficient-llama','lptune-runtime')
    if system=="Windows":
        with zipfile.ZipFile(f) as z:
            source={name(p.filename):z.read(p) for p in z.infolist() if not p.is_dir() and include(p.filename)}
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for k,v in sorted(source.items()):
                z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
        with zipfile.ZipFile(dest) as z:assert {k:z.read(k) for k in z.namelist()}==source
    else:
        with tarfile.open(f) as tg:
            source={name(p.name):tg.extractfile(p).read() for p in tg if p.isfile() and include(p.name)}
        with dest.open('wb') as output,gzip.GzipFile(filename='',fileobj=output,mode='wb',compresslevel=2,mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as tg:
            for k,v in sorted(source.items()):
                info=tarfile.TarInfo(k)
                info.mode=0o755 if k.endswith('/'+exe) else 0o644
                info.size=len(v)
                tg.addfile(info,io.BytesIO(v))
        with tarfile.open(dest) as tg:assert {p.name:tg.extractfile(p).read() for p in tg}==source
    assert len(source)>2 and 'lptune-runtime/'+exe in source and not any('.safetensors' in k for k in source)
    print(system,dest.name,dest.stat().st_size,sha(dest),len(source))
