"""Execute each notebook in an isolated kernel and reconcile source coverage."""
import json
import os
import sys
import csv
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
import ast

home = Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'src'))
from lab import inventory, COLUMNS


def mapping(reports):
    """Match observed calls to definitions including decorated methods."""
    with (home/'coverage.csv').open('w',newline='',encoding='utf8') as out:
        writer = csv.writer(out)
        writer.writerow(['Source','Method','Line','Planned','Observed notebooks','Status','Dependency or fixture'])
        for path,name,line in inventory():
            planned = ('07' if 'NLP' in path or 'nlp_' in path or 'PreprocessedDocument' in path
                       else '05' if 'image_processing' in path else '06' if 'ocr/' in path or 'OCR' in path
                       else '01' if 'DataController' in path else '08' if 'Excel' in path or 'CSV' in path
                       else '02 04' if 'document_processing' in path else '10')
            tree = ast.parse((home.parent/'src'/path).read_text(encoding='utf-8-sig'))
            node = next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.lineno==line)
            first = min([line]+[d.lineno for d in node.decorator_list])
            hits = [k for k,r in reports.items() if any(p==path and m==name.split('.')[-1]
                    and first<=l<=line for p,m,l in r['calls'])]
            dep = ('Live OCR requires local engine and weights' if 'providers/' in path else
                   'Generated documents' if 'parsers/' in path else '')
            writer.writerow([path,name,line,planned,' '.join(hits),'exercised' if hits else 'untested',dep])


if __name__ == '__main__':
    if '--plan' in sys.argv:
        mapping({})
        sys.exit()
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager
    reports = {}
    with TemporaryDirectory() as tmp:
        spec = Path(tmp)/'docnexus'
        spec.mkdir()
        (spec/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher',
            '-f','{connection_file}'],display_name='DocNexus',language='python')))
        os.environ['JUPYTER_PATH'] = str(Path(tmp)/'jupyter')
        kernels = Path(tmp)/'jupyter/kernels'
        kernels.mkdir(parents=True)
        spec.rename(kernels/'docnexus')
        for file in sorted(home.glob('[0-9]*.ipynb')):
            print(file.name,flush=True)
            report = Path(tmp)/'report.json'
            os.environ['DOCNEXUS_REPORT'] = str(report)
            book = nbformat.read(file,as_version=4)
            nbformat.validate(book)
            NotebookClient(book,kernel_name='docnexus',timeout=180).execute(cwd=str(home))
            data = json.loads(report.read_text(encoding='utf8'))
            report.unlink()
            reports[file.name[:2]] = data
            print(Counter(row[5] for row in data['rows']),flush=True)
            mapping(reports)
            with (home/'results.csv').open('w',encoding='utf8',newline='') as f:
                writer = csv.writer(f)
                writer.writerow(COLUMNS)
                for r in reports.values():
                    writer.writerows(r['rows'])
    sys.exit(any(row[5]=='FAIL' for r in reports.values() for row in r['rows']))
