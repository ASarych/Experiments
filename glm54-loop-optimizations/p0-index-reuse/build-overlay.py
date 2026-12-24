
"""Build the P0 overlay from the exact installed source/build without modifying them.

Run in x64 MSVC developer prompt. No full build: only changed four TUs and two DLLs.
"""
from pathlib import Path
import argparse, hashlib, json, os, re, shutil, shlex, subprocess
ap=argparse.ArgumentParser()
ap.add_argument("--source",required=True,type=Path)
ap.add_argument("--build",required=True,type=Path)
ap.add_argument("--out",required=True,type=Path)
ap.add_argument("--cuda-lib",required=True,type=Path)
a=ap.parse_args()
source,build,out=(x.resolve() for x in (a.source,a.build,a.out))
for parent in (source,build):
    if out==parent or out.is_relative_to(parent) or parent.is_relative_to(out):
        raise SystemExit("out must be disjoint from source and build")
if out.exists() and any(out.iterdir()):
    raise SystemExit("out must be empty")
out.mkdir(parents=True,exist_ok=True)
stage,objects,binaries=(out/x for x in ("src","obj","bin"))
for p in (stage,objects,binaries): p.mkdir()
here=Path(__file__).resolve().parent
manifest=json.loads((here/"source-hashes.json").read_text())
for rel,entry in manifest.items():
    p=source/rel
    if hashlib.sha256(p.read_bytes()).hexdigest()!=entry["base_sha256"]:
        raise SystemExit(f"exact local source mismatch: {rel}")
    dst=stage/rel; dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(p.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
subprocess.run(["git","apply","--check",str(here/"p0-index-reuse.patch")],cwd=stage,check=True)
subprocess.run(["git","apply",str(here/"p0-index-reuse.patch")],cwd=stage,check=True)
for rel,entry in manifest.items():
    if hashlib.sha256((stage/rel).read_bytes()).hexdigest()!=entry["modified_sha256"]:
        raise SystemExit(f"patched source hash mismatch: {rel}")
for p in (build/"bin").glob("*"):
    if p.is_file(): shutil.copy2(p,binaries/p.name)
wanted={"fattn.cu","ggml-cuda.cu","llama-graph.cpp","llama-context.cpp"}
found=set()
for entry in json.loads((build/"compile_commands.json").read_text()):
    original=Path(entry["file"]); name=original.name
    if name not in wanted: continue
    rel=original.relative_to(source)
    cmd=entry["command"].replace(str(original),str(stage/rel))
    cmd=cmd.replace(" -x cu -c ",f' -I"{source/"ggml/src/ggml-cuda"}" -x cu -c ')
    if name.endswith(".cu"):
        cmd,count=re.subn(r" -o \S+ -Xcompiler=-Fd\S+",lambda _:f' -o "{objects/(name+".obj")}"',cmd)
    else:
        cmd,count=re.subn(r"/Fo\S+ /Fd\S+",lambda _:f'/Fo"{objects/(name+".obj")}" /Fd"{objects/"p0.pdb"}"',cmd)
    if count!=1 or str(stage/rel) not in cmd:
        raise SystemExit(f"unable to isolate command: {name}")
    (objects/(name+".command.txt")).write_text(cmd)
    print("COMPILE",name,flush=True)
    with (objects/(name+".log")).open("w") as log:
        subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    found.add(name)
if found!=wanted: raise SystemExit(f"missing compile units: {wanted-found}")
ninja=(build/"build.ninja").read_text()
cache=(build/"CMakeCache.txt").read_text()
link=Path(re.search(r"^CMAKE_LINKER:FILEPATH=(.*)$",cache,re.M).group(1))
for name in ["ggml-cuda","llama"]:
    line=next(x for x in ninja.splitlines() if x.startswith("build bin\\"+name+".dll "))
    deps=line.split(": ",1)[1].split(" | ",1)[0].split()[1:]
    objs=[]
    for dep in deps:
        q=Path(dep)
        if dep.endswith(".obj"):
            replacement=objects/q.name
            objs.append(str(replacement if replacement.is_file() and q.name.removesuffix(".obj") in wanted else build/q))
    block=ninja.split(line+"\n",1)[1].split("\n\n",1)[0]
    library_line=next(x.strip().split(" = ",1)[1] for x in block.splitlines() if x.strip().startswith("LINK_LIBRARIES = "))
    libs=[]
    for item in shlex.split(library_line,posix=False):
        item=item.strip('"')
        if "\\" in item and not Path(item).is_absolute(): item=str(build/item)
        if name=="llama" and item.endswith("ggml-cuda.lib"):
            item=str(objects/"ggml-cuda.lib")
        libs.append(item)
    args=["/nologo","/DLL","/MACHINE:X64","/INCREMENTAL:NO",f"/OUT:{binaries/(name+'.dll')}",f"/IMPLIB:{objects/(name+'.lib')}",f"/PDB:{objects/(name+'.pdb')}"]+objs+libs
    rsp=objects/(name+".rsp")
    rsp.write_text("\n".join('"'+x+'"' if " " in x else x for x in args))
    print("LINK",name,flush=True)
    with (objects/(name+".link.log")).open("w") as log:
        subprocess.run([str(link),"@"+str(rsp)],cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,
                       env=dict(os.environ,LIB=str(a.cuda_lib.resolve())+";"+os.environ.get("LIB","")))
print("Output",binaries)

