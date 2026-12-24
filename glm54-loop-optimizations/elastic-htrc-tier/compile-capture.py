
from pathlib import Path
import re,json,subprocess,shutil,os
d=Path(r'D:\GLM54-Loop-P0-20261224\tier-capture')
b=Path(r'E:\Qwen3.8-27B-GGUF\ws40-patched-build')
r=Path(r'E:\Qwen3.8-27B-GGUF\prismml-looped-src')
h=d/'src/ggml/src/ggml-cuda/fattn-htrc.cuh'
s=h.read_text()
if 'bool ggml_cuda_is_elastic_kv(ggml_backend_buffer_t,int);' not in s:
 s=s.replace('bool ggml_cuda_elastic_backing_stats(const ggml_tensor *, uint64_t &, uint64_t &, uint64_t &);','bool ggml_cuda_elastic_backing_stats(const ggml_tensor *, uint64_t &, uint64_t &, uint64_t &);\nbool ggml_cuda_is_elastic_kv(ggml_backend_buffer_t,int);')
 h.write_text(s,newline='\n')
fa=d/'src/ggml/src/ggml-cuda/fattn.cu'

(d/'obj').mkdir(exist_ok=True);(d/'bin').mkdir(exist_ok=True)
# Preserve actual production executable, server and common DLLs in output.
# Candidate CUDA/core DLLs will be overlaid, not silently substitute server.
for f in Path(r'D:\Runtime\internal\llama').glob('*'):
 if f.is_file(): shutil.copy2(f,d/'bin'/f.name)
wanted={'fattn.cu','ggml-cuda.cu','llama-kv-cache.cpp'}
shutil.copy2(Path(r'D:\GLM54-Loop-P0-20261224\tier\obj\llama-kv-cache.cpp.obj'),d/'obj'/'llama-kv-cache.cpp.obj')
for item in json.loads((b/'compile_commands.json').read_text()):
 f=Path(item['file']);n=f.name
 if n not in wanted or n=='llama-kv-cache.cpp':continue
 rel=f.relative_to(r);command=item['command'].replace(str(f),str(d/'src'/rel))
 command=command.replace(' -x cu -c ',f' -I"{r/"ggml/src/ggml-cuda"}" -x cu -c ')
 if n.endswith('.cu'): command=re.sub(r' -o \S+ -Xcompiler=-Fd\S+',lambda _:f' -o "{d/"obj"/(n+".obj")}"',command)
 else: command=re.sub(r'/Fo\S+ /Fd\S+',lambda _:f'/Fo"{d/"obj"/(n+".obj")}" /Fd"{d/"obj"/"tier.pdb"}"',command)
 print('COMPILE',n,flush=True)
 (d/'obj'/f'{n}.command.txt').write_text(command)
 with (d/'obj'/f'{n}.log').open('w') as out:
  cp=subprocess.run(command,cwd=d,stdout=out,stderr=subprocess.STDOUT,creationflags=0x4000)
 if cp.returncode:raise RuntimeError((n,cp.returncode))
ninja=(b/'build.ninja').read_text();link=Path(r'E:\Visual Studio\18\BuildTools\VC\Tools\MSVC\14.51.36231\bin\Hostx64\x64\link.exe')
import shlex
for name in ['ggml-cuda','llama']:
 start=next(x for x in ninja.splitlines() if x.startswith('build bin\\'+name+'.dll '))
 deps=start.split(': ',1)[1].split(' | ',1)[0].split()[1:]
 objs=[]
 for dep in deps:
  q=Path(dep)
  if dep.endswith('.obj'):
   qq=d/'obj'/q.name
   objs.append(str(qq if qq.is_file() and q.name.removesuffix('.obj') in wanted else b/q))
 libs=ninja.split(start+'\n',1)[1].split('\n\n',1)[0]
 line=next(x.strip().split(' = ',1)[1] for x in libs.splitlines() if x.strip().startswith('LINK_LIBRARIES = '))
 outlibs=[]
 for item in shlex.split(line,posix=False):
  l=item.strip('"')
  if '\\' in l and not Path(l).is_absolute():l=str(b/l)
  if name=='llama' and l.endswith('ggml-cuda.lib'):l=str(d/'obj'/'ggml-cuda.lib')
  outlibs.append(l)
 rsp=d/'obj'/f'{name}.rsp'
 args=['/nologo','/DLL','/MACHINE:X64','/INCREMENTAL:NO',f'/OUT:{d/"bin"/(name+".dll")}',f'/IMPLIB:{d/"obj"/(name+".lib")}',f'/PDB:{d/"obj"/(name+".pdb")}']+objs+outlibs
 rsp.write_text('\n'.join('"'+x+'"' if ' ' in x else x for x in args))
 with (d/'obj'/f'{name}.link.log').open('w') as out:
  cp=subprocess.run([str(link),'@'+str(rsp)],cwd=d,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,LIB=r'E:\CUDA Tollkit\lib\x64;'+os.environ.get('LIB','')),creationflags=0x4000)
 print('LINK',name,cp.returncode,flush=True)
 if cp.returncode:raise RuntimeError((name,cp.returncode))

