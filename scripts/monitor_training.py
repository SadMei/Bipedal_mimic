"""Read-only run monitor and TensorBoard curves, without cross-environment benchmarks."""
import argparse
from datetime import datetime
import json
import math
import shutil
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.tasks.supermimic.rl.metric_schema import classified_metrics


def main():
  from torch.utils.tensorboard import SummaryWriter
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run-dir',type=Path,required=True)
  parser.add_argument('--exit-file',type=Path,required=True)
  parser.add_argument('--start-iteration',type=int,default=0,
    help='On resume, preserve earlier TensorBoard history and replace later steps')
  args=parser.parse_args()
  if args.start_iteration < 0:parser.error('--start-iteration must be nonnegative')
  while not (args.run_dir/'config.json').exists():
    if args.exit_file.exists():raise RuntimeError('Training exited during initialization')
    time.sleep(5)
  writer=SummaryWriter(str(args.run_dir/'tensorboard'),flush_secs=20,
    purge_step=args.start_iteration+1 if args.start_iteration else None)
  offset=0
  latest={}
  seen=set()
  nonfinite=[]
  target=json.loads((args.run_dir/'config.json').read_text())['total_iterations']
  try:
    while True:
      metrics=args.run_dir/'metrics.jsonl'
      if metrics.exists():
        with metrics.open() as stream:
          stream.seek(offset)
          while True:
            position=stream.tell()
            line=stream.readline()
            if not line.endswith('\n'):
              offset=position
              break
            latest=json.loads(line)
            step=latest['iteration']
            if step <= args.start_iteration:continue
            for key,value in latest.items():
              if isinstance(value,(int,float)) and not math.isfinite(value):
                nonfinite.append({'iteration':step,'key':key})
            values=classified_metrics(latest)
            for key in ('environment_steps','seconds','learning_rate','peak_gpu_memory_gib'):
              if key in latest:values['train/'+key]=latest[key]
            if latest.get('collected_this_iteration'):
              values['RL/train_reward_per_step']=latest['real_reward_per_step']
            if 'ankle_fault_total_leg_incidents' in latest:
              values['physics/ankle_fault_total_leg_incidents']=latest['ankle_fault_total_leg_incidents']
            for key,value in values.items():
              if isinstance(value,(int,float)) and math.isfinite(value):writer.add_scalar(key,value,step)
      for path in sorted(args.run_dir.glob('evaluation_*.json')):
        if path.name in seen:continue
        try:report=json.loads(path.read_text())
        except json.JSONDecodeError:continue
        if report['iteration'] <= args.start_iteration and args.start_iteration:
          seen.add(path.name)
          continue
        for key,value in {'normalized_return':report['normalized_return'],
          'success_rate':report['successes']/len(report['motions']),
          'mean_completion':report['mean_completion']}.items():
          writer.add_scalar('RL/eval_'+key,value,report['iteration'])
        seen.add(path.name)
      status={'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'iteration':latest.get('iteration',0),'target_iterations':target,
        'disk_free_gib':shutil.disk_usage(args.run_dir).free/1024**3,
        'last_metrics':latest,'nonfinite_metrics':nonfinite[-20:],
        'training_exit_code':int(args.exit_file.read_text()) if args.exit_file.exists() else None}
      temporary=args.run_dir/'monitor_status.json.tmp'
      temporary.write_text(json.dumps(status,indent=2)+'\n')
      temporary.replace(args.run_dir/'monitor_status.json')
      writer.flush()
      if args.exit_file.exists():break
      time.sleep(30)
  finally:writer.close()


if __name__=='__main__':main()
