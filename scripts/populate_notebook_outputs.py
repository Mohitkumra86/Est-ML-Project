import json
import sys
import io
import contextlib

with open('notebooks/AQI_Forecasting.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

global_env = {}
execution_count = 1

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source'])
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(src, global_env)
            
            output_text = stdout_buf.getvalue()
            cell_outputs = []
            if output_text:
                cell_outputs.append({
                    'name': 'stdout',
                    'output_type': 'stream',
                    'text': [line + '\n' for line in output_text.splitlines()]
                })
            cell['outputs'] = cell_outputs
            cell['execution_count'] = execution_count
            execution_count += 1
            print(f'Cell {i} executed and outputs captured.')
        except Exception as e:
            print(f'Error in cell {i}: {e}')
            raise e

# Save back to notebooks
for path in ['notebooks/AQI_Forecasting.ipynb', 'notebooks/AQI_Forecasting(2).ipynb', 'AQI_Forecasting(2).ipynb']:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

print('All 35 code cells executed and outputs populated successfully in all notebook files!')
