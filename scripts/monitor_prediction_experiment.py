"""Monitor a named run, export TensorBoard and evaluate immutable CPU benchmarks.

Never modifies checkpoints, restarts training, or changes hyperparameters.
"""

import argparse
import datetime
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.tasks.supermimic.rl.metric_schema import classified_metrics


def write_json(path,data):
  temporary=path.with_suffix(".json.tmp")
  temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
  temporary.replace(path)


def main():
  from torch.utils.tensorboard import SummaryWriter
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir",type=Path,required=True)
  parser.add_argument("--exit-file",type=Path,required=True)
  parser.add_argument("--benchmark",type=Path,required=True)
  parser.add_argument("--purge-step",type=int,help="Hide abandoned TensorBoard steps after checkpoint rollback")
  args=parser.parse_args()
  run=args.run_dir.resolve()
  # The training entrypoint creates its own output and refuses an existing one.
  while not (run/"config.json").exists():
    if args.exit_file.exists():
      raise RuntimeError("Training exited before creating its config")
    time.sleep(5)
  target=json.loads((run/"config.json").read_text())["total_iterations"]
  writer=SummaryWriter(str(run/"tensorboard"),flush_secs=20,purge_step=args.purge_step)
  offset=0
  latest=None
  seconds=[]
  cumulative=0.
  eval_seen=set()
  benchmark_seen=set()
  attempted=set()
  active=None
  benchmark_log=None
  benchmark_errors=[]
  while True:
    metrics=run/"metrics.jsonl"
    if metrics.exists():
      with metrics.open() as stream:
        stream.seek(offset)
        while True:
          position=stream.tell()
          line=stream.readline()
          if not line.endswith("\n"):
            offset=position
            break
          row=json.loads(line)
          latest=row
          step=row["iteration"]
          seconds.append(row["seconds"])
          seconds=seconds[-200:]
          cumulative+=row["seconds"]
          values=classified_metrics(row)
          for key in ("enlnn_energy","enlnn_residual","enlnn_anchor"):
            if "wm_"+key in row:
              values["loss/world_model/"+key]=row["wm_"+key]
          for source,tag in {
            "environment_steps":"train/environment_steps","learning_rate":"train/learning_rate",
            "seconds":"performance/iteration_seconds","world_model_seconds":"performance/world_model_seconds",
            "policy_and_critic_seconds":"performance/policy_and_critic_seconds","peak_gpu_memory_gib":"performance/peak_gpu_memory_gib",
          }.items():
            if source in row:
              values[tag]=row[source]
          values["performance/cumulative_update_hours"]=cumulative/3600
          if row.get("collected_this_iteration"):
            values["RL/train_reward_per_step"]=row["real_reward_per_step"]
            values["RL/train_physical_failures_per_transition"]=row["physical_failures"]/row["collected_transitions"]
            if row.get("episodes_ended"):
              values["RL/train_episode_return"]=row["episode_returns_sum"]/row["episodes_ended"]
              values["RL/train_episode_length_s"]=0.02*row["episode_steps_sum"]/row["episodes_ended"]
          for key,value in values.items():
            if isinstance(value,(int,float)) and math.isfinite(value):
              writer.add_scalar(key,value,step)
    for path in sorted(run.glob("evaluation_*.json")):
      if path.name in eval_seen:
        continue
      try:
        report=json.loads(path.read_text())
      except json.JSONDecodeError:
        continue
      for key,value in {
        "RL/eval_normalized_return":report["normalized_return"],
        "RL/eval_success_rate":report["successes"]/len(report["motions"]),
        "RL/eval_mean_completion":report["mean_completion"],
      }.items():
        writer.add_scalar(key,value,report["iteration"])
      eval_seen.add(path.name)
    if active and active.poll() is not None:
      if active.returncode:
        benchmark_errors.append({"checkpoint":active.checkpoint,"exit_code":active.returncode})
      benchmark_log.close()
      active=None
    for path in sorted(run.glob("prediction_*.json")):
      if path.name in benchmark_seen:
        continue
      report=json.loads(path.read_text())
      for horizon,row in report["horizons"].items():
        for key,value in row.items():
          if key.endswith(("_rmse","_m")) and value is not None:
            writer.add_scalar(f"prediction/{horizon}_steps/{key}",value,report["iteration"])
      benchmark_seen.add(path.name)
    pending=[p for p in sorted(run.glob("world_model_iteration_*.pt"))
      if p.name not in attempted and not (run/("prediction_"+p.stem.rsplit("_",1)[1]+".json")).exists()]
    if active is None and pending:
      checkpoint=pending[0]
      suffix=checkpoint.stem.rsplit("_",1)[1]
      benchmark_log=(run/f"prediction_{suffix}.log").open("a")
      active=subprocess.Popen([sys.executable,str(Path(__file__).with_name("evaluate_prediction_benchmark.py")),
        "--world",str(checkpoint),"--benchmark",str(args.benchmark.resolve()),
        "--output",str(run/f"prediction_{suffix}.json"),"--device","cpu"],
        stdout=benchmark_log,stderr=subprocess.STDOUT)
      active.checkpoint=str(checkpoint)
      attempted.add(checkpoint.name)
    exit_code=int(args.exit_file.read_text()) if args.exit_file.exists() else None
    iteration=latest["iteration"] if latest else 0
    finite=all(math.isfinite(v) for v in (latest or {}).values() if isinstance(v,(int,float)))
    status={
      "checked_at":datetime.datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
      "run":str(run),"target_iterations":target,"iteration":iteration,
      "state":("completed" if exit_code==0 and iteration>=target else "failed") if exit_code is not None else "running",
      "exit_code":exit_code,"numeric_metrics_finite":finite,
      "disk_free_gib":shutil.disk_usage(run).free/2**30,
      "recent_seconds_per_iteration":sum(seconds)/len(seconds) if seconds else None,
      "remaining_update_hours_excluding_evaluation":(target-iteration)*sum(seconds)/len(seconds)/3600 if seconds else None,
      "metrics_age_seconds":time.time()-metrics.stat().st_mtime if metrics.exists() else None,
      "latest_metrics":latest,"prediction_process":active.pid if active else None,
      "prediction_failures":benchmark_errors,
    }
    # A live PID alone does not establish progress. Full evaluation normally
    # takes about 10 minutes; flag a half-hour without new iterations.
    if exit_code is None and status["metrics_age_seconds"] is not None and status["metrics_age_seconds"] > 1800:
      status["state"]="stalled"
    failure=run/"failure.json"
    if failure.exists():
      status["failure"]=json.loads(failure.read_text())
    write_json(run/"monitor_status.json",status)
    writer.flush()
    print(f"{status['checked_at']} | {status['state']} | {iteration}/{target} | finite={finite} | free={status['disk_free_gib']:.2f} GiB",flush=True)
    if exit_code is not None and active is None and not pending:
      writer.close()
      return
    time.sleep(20)


if __name__=="__main__":
  main()
