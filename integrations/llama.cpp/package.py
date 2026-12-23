"""Package an isolated server and pinned adapter. Users supply the CUDA runtime."""
import argparse
from pathlib import Path
import json
import shutil
import tarfile
import zipfile
from latentport.lptune.bundle import DIGEST, inspect_bundle, sha256


def package(source, binary, bundle, target, windows, launcher=None):
    inspect_bundle(bundle)
    target.mkdir(parents=True, exist_ok=False)
    shutil.copy2(binary, target / binary.name)
    cache=target/"cache"/"lptune"/DIGEST
    cache.mkdir(parents=True)
    for part in ("lptune.safetensors","lptune.json"):
        shutil.copy2(bundle/part, cache/part)
    inspect_bundle(cache)
    notices=target/"notices"
    notices.mkdir()
    shutil.copyfile(source/"LICENSE",notices/"llama.cpp-LICENSE")
    shutil.copytree(source/"licenses",notices/"llama.cpp-licenses")
    shutil.copyfile(Path(__file__).resolve().parents[2]/"LICENSE",notices/"LatentPort-source-LICENSE")
    commands = target/"bin"
    commands.mkdir()
    (target/".lptune-install").write_text("LPTune-Qwen4-35b-Efficient\n", encoding="ascii")
    if windows:
        if not launcher:
            raise ValueError("Windows packaging requires the compiled launcher")
        shutil.copy2(launcher, commands/"llama-server.exe")
    else:
        (target/"llama-server").chmod(0o755)
        shutil.copyfile(Path(__file__).with_name("launcher.sh"), commands/"llama-server")
        (commands/"llama-server").chmod(0o755)
    for component in ("lptune.json", "lptune.safetensors"):
        if sha256(cache/component) != sha256(bundle/component):
            raise ValueError("Adapter copy failed verification")
    (target/"README.txt").write_text(
        "Unsigned LPTune-Qwen4-35b-Efficient.\n"
        "Run the matching installer beside the archive. Use the first shard of the original "
        "three ggml-org Q4_K_M files. Requires one compatible NVIDIA GPU, CUDA 13 and cuBLAS.\n"
        "llama-server -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 "
        "--lptune latentport/LPTune-Qwen4-35b-Efficient --lptune-strength 1.0\n"
        "Without --lptune, the launcher prefers an existing llama-server on PATH.\n",
        encoding="utf-8")
    files=sorted(p for p in target.rglob("*") if p.is_file())
    index={p.relative_to(target).as_posix():dict(sha256=sha256(p),size=p.stat().st_size) for p in files}
    (target/"checksums.json").write_text(json.dumps(index,indent=2)+"\n")
    if windows:
        archive=Path(str(target)+".zip")
        manifest=target/"checksums.json"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p in files+[target/"checksums.json"]:
                z.write(p,p.relative_to(target.parent))
    else:
        # NTFS chmod does not add POSIX execute bits to Python's tar header.
        def unix_mode(member):
            member.mode=0o755 if member.isdir() or member.name.endswith("/llama-server") else 0o644
            return member
        archive=Path(str(target)+".tar.gz")
        manifest=target/"SHA256SUMS"
        manifest.write_text("".join(v["sha256"]+"  "+k+"\n" for k,v in index.items()),
                            encoding="utf-8",newline="\n")
        with tarfile.open(archive,"w:gz",compresslevel=2) as z:
            z.add(target,arcname=target.name,filter=unix_mode)
    installer=target.parent/("lptune.ps1" if windows else "lptune")
    template=Path(__file__).with_name("install.ps1" if windows else "install.sh")
    script=(template.read_text("utf-8").replace("@ARCHIVE_HASH@",sha256(archive))
            .replace("@INDEX_HASH@",sha256(manifest)).replace("@ARCHIVE@",archive.name)
            .replace("@FOLDER@",target.name))
    installer.write_text(script,encoding="utf-8",newline="\n")
    if not windows:
        installer.chmod(0o755)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("source","binary","bundle","target"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--launcher",type=Path)
    args=parser.parse_args()
    package(args.source,args.binary,args.bundle,args.target,bool(args.launcher),args.launcher)
