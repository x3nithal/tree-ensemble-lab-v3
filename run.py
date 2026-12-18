"""Запуск из терминала без сервера Jupyter. Исходные ноутбуки остаются чистыми."""
import os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

root = Path(__file__).resolve().parent
os.chdir(root)
os.environ['MPLBACKEND'] = 'Agg'
Path('results').mkdir(exist_ok=True)
shell = InteractiveShell.instance()
for path in sorted(Path('notebooks').glob('*.ipynb')):
    print(path, flush=True)
    shell.reset(new_session=False)
    nb = nbformat.read(path, as_version=4)
    count = 0
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        count += 1
        print('  Блок', count, cell.source.splitlines()[0][:60], flush=True)
        with capture_output() as cap:
            result = shell.run_cell(cell.source)
        result.raise_error()
        cell.execution_count = count
        for stream in ('stdout', 'stderr'):
            value = getattr(cap, stream)
            if value:
                cell.outputs.append(nbformat.v4.new_output('stream', name=stream, text=value))
        for item in cap.outputs:
            cell.outputs.append(nbformat.v4.new_output('display_data', data=item.data,
                                                       metadata=item.metadata))
    nbformat.validate(nb)
    nbformat.write(nb, Path('results') / path.name)
print('Готово. Вывод и таблицы в results/, графики в figures/.')
