"""Run the whole project in order.  python run_all.py"""
import subprocess
import sys
import time

STAGES = [
    'stage1_dataset_selection.py',
    'stage2_preprocessing.py',
    'stage3_rdd.py',
    'stage4_dataframe.py',
    'stage5_spark_sql.py',
    'stage6_ml.py',
    'stage7_final_results.py',
]

for stage in STAGES:
    t0 = time.time()
    print(f"\n{'=' * 78}\nRUNNING {stage}\n{'=' * 78}", flush=True)
    result = subprocess.run([sys.executable, stage], capture_output=True, text=True)
    with open(f'logs/{stage}.log', 'w') as fh:
        fh.write(result.stdout + '\n--- STDERR ---\n' + result.stderr)
    print(result.stdout[-4000:])
    if result.returncode != 0:
        print('FAILED:', stage)
        print(result.stderr[-3000:])
        sys.exit(1)
    print(f'-- {stage} finished in {time.time() - t0:.0f}s', flush=True)
print('\nALL STAGES FINISHED')
