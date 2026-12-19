"""Shared notebook fixtures, timing and runtime coverage."""
import ast
import contextlib
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from helpers.config import Settings

HOME = Path(__file__).resolve().parent
SRC = HOME.parent / 'src'
COLUMNS = ['Test ID','Function or method','Test scenario','Expected result',
           'Actual result','Status','Execution time','Error details']


def inventory():
    """Yield source locations and qualified names for production functions."""
    for path in sorted(SRC.rglob('*.py')):
        if 'tests' in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                parent = next((c.name+'.' for c in tree.body
                               if isinstance(c, ast.ClassDef) and node in c.body), '')
                yield str(path.relative_to(SRC).as_posix()), parent+node.name, node.lineno


class Lab:
    """Collect assertions and observe production calls in a fresh kernel."""

    def __init__(self, number):
        """Prepare isolated settings and temporary files for one notebook."""
        self.number = number
        self.temp = TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.rows = []
        self.descriptions = {}
        self.calls = set()
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(patch.dict(Settings.model_config, env_file=None))
        self.stack.enter_context(patch.dict(os.environ, APP_NAME='Lab', APP_VERSION='1',
            FILE_MAX_SIZE='1', FILE_DEFAULT_CHUNK_SIZE='1024', OCR_ENABLED='false',
            FILE_ALLOWED_TYPES=json.dumps(['text/plain','application/pdf','image/png','text/csv'])))
        self.settings = Settings()
        self.old = sys.getprofile(), threading.getprofile()
        self.files = {os.path.normcase(str(SRC/p)):p for p,_,_ in inventory()}
        self.cache = {}
        threading.setprofile(self.observe)
        sys.setprofile(self.observe)

    def observe(self, frame, event, arg):
        """Record calls by file, line and name without retaining arguments."""
        if event == 'call':
            c = frame.f_code
            if c.co_filename not in self.cache:
                self.cache[c.co_filename] = self.files.get(os.path.normcase(c.co_filename))
            path = self.cache[c.co_filename]
            if path:
                self.calls.add((path,c.co_name,c.co_firstlineno))

    def add(self, name, case, expected, actual, status, seconds, error=''):
        """Append one outcome with elapsed seconds."""
        self.rows.append([f'{self.number}-{len(self.rows)+1:03}',name,case,str(expected),
                          str(actual),status,round(seconds,6),error])

    def check(self, name, case, expected, action, raises=None):
        """Compare a callable result or expected exception with a reference.

        Args:
            name: Target under test.
            case: Input description.
            expected: Reference value.
            action: Zero argument probe.
            raises: Optional expected exception type.
        """
        start = time.perf_counter()
        actual = 'no return'
        try:
            if raises:
                expected = raises.__name__
                try:
                    action()
                except raises as exc:
                    actual = type(exc).__name__
                else:
                    raise AssertionError(f"Expected {expected} to be raised")
            else:
                actual = action()
                if actual != expected:
                    raise AssertionError(f'{actual!r} != {expected!r}')
        except Exception as exc:
            self.add(name,case,expected,actual,'FAIL',time.perf_counter()-start,repr(exc))
        else:
            self.add(name,case,expected,actual,'PASS',time.perf_counter()-start)

    def pytest_collection_finish(self, session):
        """Record the first line of each collected test's documentation."""
        for item in session.items:
            self.descriptions[item.nodeid] = (item.obj.__doc__ or item.name).strip().splitlines()[0]

    def pytest_runtest_logreport(self, report):
        """Include parameterized pytest calls and fixture problems."""
        if report.when == 'call' or not report.passed:
            self.add(report.nodeid.split('::')[-1].split('[')[0],report.nodeid,
                     self.descriptions.get(report.nodeid,'fixture succeeds'),report.outcome,
                     dict(passed='PASS',failed='FAIL',skipped='SKIPPED')[report.outcome],
                     report.duration, str(report.longrepr or '')[-800:])

    def suite(self, path, expression=''):
        """Run repository fixtures and assertions with cache writes disabled."""
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = pytest.main([str(SRC/'tests'/path),'-q','-p','no:cacheprovider',
                                '-k',expression], plugins=[self])
        if code not in (0,1):
            self.add('pytest',path,'collected',code,'FAIL',0,stream.getvalue()[-1200:])

    def finish(self):
        """Restore kernel state, display results and optionally export evidence."""
        from IPython.display import display
        sys.setprofile(self.old[0])
        threading.setprofile(self.old[1])
        self.stack.close()
        self.temp.cleanup()
        frame = pd.DataFrame(self.rows, columns=COLUMNS)
        with pd.option_context('display.max_rows',200,'display.max_colwidth',100):
            display(frame)
        print(frame.Status.value_counts().reindex(['PASS','FAIL','SKIPPED'],fill_value=0))
        print('Slowest checks (seconds)')
        display(frame.nlargest(3,'Execution time').iloc[:,[1,2,6]])
        if os.getenv('DOCNEXUS_REPORT'):
            Path(os.environ['DOCNEXUS_REPORT']).write_text(json.dumps(
                dict(rows=self.rows,calls=sorted(self.calls)),default=str),encoding='utf8')


def scan():
    """Return a small BGR invoice with known printed values."""
    a = np.full((180,480,3),255,np.uint8)
    for i,line in enumerate((HOME/'samples/invoice.txt').read_text(encoding='utf-8-sig').splitlines()):
        cv2.putText(a,line,(22,44+i*50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2,cv2.LINE_AA)
    return a


def compare(a,b,title):
    """Display a compact original and result with a shared intensity scale."""
    from IPython.display import display
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(8,2.3))
    for ax,img,label in zip(axes,[a,b],['Input',title]):
        ax.imshow(img if img.ndim==2 else cv2.cvtColor(img,cv2.COLOR_BGR2RGB),
                  cmap='gray',vmin=0,vmax=255)
        ax.set_title(label)
        ax.axis('off')
    display(fig)
    plt.close(fig)
