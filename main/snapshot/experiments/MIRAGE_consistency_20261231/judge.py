import sys
from pathlib import Path
from runpy import run_path
if __name__ == '__main__':
    sys.path[:]=[s for s in sys.path if Path(s).resolve()!=Path.cwd()]
    run_path('score_panel.py',run_name='__main__')
