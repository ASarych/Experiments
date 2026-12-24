from pathlib import Path
import subprocess,time,datetime,sys
p=Path(__file__).parent
while not (p/'stop-monitor.txt').exists():
 try:
  s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],timeout=5).decode().strip()
  with (p/'gpu-samples.csv').open('a') as f:f.write(datetime.datetime.now().isoformat()+','+s+'\n')
 except Exception as e: pass
 time.sleep(2)
