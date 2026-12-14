"""Export a checked Actor ONNX with the checkpoint's physical contract."""
import argparse
import json
from pathlib import Path

from compare_supermimic_onnx import export_actor
from src.tasks.supermimic.rl.inference import load_actor


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--checkpoint',type=Path,required=True)
  parser.add_argument('--output',type=Path,required=True)
  args=parser.parse_args()
  if args.output.exists():parser.error('Refusing to overwrite an existing ONNX')
  actor,saved,_=load_actor(args.checkpoint,None,'cpu')
  _,report=export_actor(actor,saved,args.checkpoint,args.output)
  contract={'export':report,'config':saved['config'],'simulation':saved['simulation'],
            'joint_names':saved['robot_metadata']['joint_names'],
            'default_joint_pos':saved['robot_metadata']['default_q'].tolist()}
  args.output.with_suffix('.json').write_text(json.dumps(contract,indent=2)+'\n')
  print(json.dumps(report,indent=2))


if __name__=='__main__':main()
