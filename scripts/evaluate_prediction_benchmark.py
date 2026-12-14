"""Create/evaluate immutable, paired logged-action dynamics prediction windows.

Both baseline policies contribute trajectories. Every tested world model sees
identical initial states, histories, contexts and subsequent logged actions.
These are held-out trajectories for a NEW run, not held-out motion identities;
the source baseline models trained on their own replay, which favors them.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tasks.supermimic.data.replay_buffer import ReplayBuffer
from src.tasks.supermimic.models.world_model import GROUP_NAMES, state_errors
from src.tasks.supermimic.rl.inference import load_world_model

HORIZONS = (1, 8, 32, 64, 100)


def digest(path):
  result = hashlib.sha256()
  with Path(path).open("rb") as stream:
    while chunk := stream.read(1024*1024):
      result.update(chunk)
  return result.hexdigest()


def build(sources, output, windows, seed):
  if output.exists():
    raise ValueError("Refusing to overwrite an immutable benchmark")
  batches, provenance = [], []
  generator = torch.Generator().manual_seed(seed)
  clips, names = None, None
  for source in sources:
    saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if clips is not None and (clips != saved["clips"] or names != saved["robot_metadata"]["joint_names"]):
      raise ValueError("Benchmark sources must share motion and joint ordering")
    clips, names = saved["clips"], saved["robot_metadata"]["joint_names"]
    replay = ReplayBuffer.from_state_dict(saved["replay"], device="cpu")
    candidates = replay.window_indices(100,require_full=True,world_history_length=32)
    if len(candidates) < windows:
      raise ValueError(f"Only {len(candidates)} full windows available in {source}")
    indices = candidates[torch.randperm(len(candidates),generator=generator)[:windows]]
    batches.append(replay.gather_windows(indices,100,world_history_length=32))
    provenance.append(dict(path=str(source.resolve()),sha256=digest(source),
      iteration=saved["iteration"],world_model_type=saved["config"].get("world_model_type","mlp"),
      windows=windows,logical_indices=indices.tolist()))
  batch = {name:torch.cat([b[name] for b in batches]) for name in batches[0]}
  output.parent.mkdir(parents=True,exist_ok=True)
  torch.save(dict(kind="paired_prediction_benchmark_v1",batch=batch,clips=clips,
    joint_names=names,sources=provenance,horizons=HORIZONS,seed=seed,dt=0.02),output)
  print(json.dumps(dict(benchmark=str(output),sha256=digest(output),windows=len(batch["state"]),sources=provenance),indent=2))


@torch.no_grad()
def evaluate(world_path, benchmark_path, output, device, batch_size):
  benchmark = torch.load(benchmark_path,map_location="cpu",weights_only=True)
  model,saved = load_world_model(world_path,None,device)
  if saved["clips"] != benchmark["clips"] or saved["robot_metadata"]["joint_names"] != benchmark["joint_names"]:
    raise ValueError("Model and benchmark motion/joint ordering differ")
  data = benchmark["batch"]
  rows = {str(h):[] for h in HORIZONS}
  for start in range(0,len(data["state"]),batch_size):
    batch = {k:v[start:start+batch_size].to(device) for k,v in data.items()}
    state = batch["state"][:,0]
    history = model.history_from_batch(batch) if model.recurrent else None
    for step in range(max(HORIZONS)):
      if model.recurrent:
        state,history=model.step(state,batch["action"][:,step],batch["context"][:,step],history)
      else:
        state=model(state,batch["action"][:,step],batch["context"][:,step])
      if step+1 in HORIZONS:
        target=batch["next_state"][:,step]
        finite=torch.isfinite(state).all(-1)
        safe=torch.where(finite[:,None],state,target)
        expected=model.kinematics(target)["body_pos_w"]
        predicted=model.kinematics(safe)["body_pos_w"]
        metrics={name+"_mse":error.square().mean(-1).cpu() for name,error in zip(GROUP_NAMES,state_errors(safe,target))}
        metrics["body_mpjpe_m"]=(predicted-expected).norm(dim=-1).mean(-1).cpu()
        metrics["finite"]=finite.cpu()
        rows[str(step+1)].append(metrics)
  result=dict(kind="paired_prediction_result_v1",checkpoint=str(world_path.resolve()),
    checkpoint_sha256=digest(world_path),iteration=saved.get("iteration"),
    world_model_type=saved["config"].get("world_model_type","mlp"),
    parameters=sum(p.numel() for p in model.parameters()),benchmark_sha256=digest(benchmark_path),
    scope="Same logged actions and initial histories. Baseline-source replay; not unseen motions or independent baseline test data.",
    sources=benchmark["sources"],horizons={})
  for h,parts in rows.items():
    values={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    finite=bool(values["finite"].all())
    row=dict(seconds=int(h)*benchmark["dt"],windows=len(values["finite"]),finite=finite,
      nonfinite_windows=int((~values["finite"]).sum()))
    # Never hide failed windows by averaging only successful predictions.
    for k,v in values.items():
      if k=="finite":
        continue
      row[k.replace("_mse","_rmse")]=float(v.mean().sqrt() if k.endswith("_mse") else v.mean()) if finite else None
    result["horizons"][h]=row
  output.parent.mkdir(parents=True,exist_ok=True)
  temporary=output.with_suffix(".json.tmp")
  temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
  temporary.replace(output)
  print(json.dumps(result["horizons"],indent=2))


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  mode=parser.add_mutually_exclusive_group(required=True)
  mode.add_argument("--build-from",type=Path,nargs="+")
  mode.add_argument("--world",type=Path)
  parser.add_argument("--benchmark",type=Path)
  parser.add_argument("--output",type=Path,required=True)
  parser.add_argument("--windows-per-source",type=int,default=32)
  parser.add_argument("--seed",type=int,default=20261129)
  parser.add_argument("--device",default="cpu")
  parser.add_argument("--batch-size",type=int,default=8)
  args=parser.parse_args()
  torch.set_num_threads(2)
  if args.build_from:
    build(args.build_from,args.output,args.windows_per_source,args.seed)
  else:
    if not args.benchmark:
      parser.error("--benchmark is required with --world")
    evaluate(args.world,args.benchmark,args.output,args.device,args.batch_size)


if __name__=="__main__":
  main()
