"""Reproducible offline demo; stage selection permits bounded execution and resumption."""
import argparse, subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STAGES=('neural_demo','intelligence_demo','visual_memory_demo','video_memory_demo','evidence_demo','simulation_demo','representation_benchmark','recall_benchmark','review_video_demo','shift_benchmark','paired_benchmark','workbench')
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=STAGES,action='append'); args=p.parse_args()
    for name in args.stage or STAGES:
        start=time.perf_counter(); print(f'Running {name}',flush=True)
        subprocess.run([sys.executable,str(ROOT/'scripts'/f'{name}.py')],cwd=ROOT,check=True)
        print(f'Passed {name}: {time.perf_counter()-start:.2f}s',flush=True)
if __name__=='__main__': main()
