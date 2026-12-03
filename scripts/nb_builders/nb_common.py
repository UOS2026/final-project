"""Cells shared by both notebook builders."""

ENV_MD = r"""
## 0. 실행 환경 점검 (가장 먼저 실행)

이 셀은 표준 라이브러리만 쓰므로 어떤 커널에서도 돌아갑니다.
- 지금 커널의 Python 경로를 출력하고, 필요한 패키지(numpy, pandas, scipy, scikit-learn, matplotlib, joblib)가 있는지 확인합니다.
- 없으면 **지금 커널의 Python에** 설치를 시도합니다.
- 설치가 안 되면(인터넷 차단 등) 팀 venv 커널을 고르는 방법을 출력합니다.
  - UBAI에서는 `cd ~/ailab_final && source venv/bin/activate && python -m ipykernel install --user --name abide --display-name "abide venv"`를 한 번 실행한 뒤, Jupyter에서 Kernel → Change kernel → **abide venv**를 고르면 됩니다.
"""

ENV_CODE = r"""
import sys, subprocess, importlib, importlib.util

REQUIRED = {'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy', 'sklearn': 'scikit-learn',
            'matplotlib': 'matplotlib', 'joblib': 'joblib'}


def _missing():
    importlib.invalidate_caches()
    return [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]


print('kernel python:', sys.executable)
miss = _missing()
if miss:
    print('없는 패키지:', miss, '→ 이 커널에 설치를 시도합니다')
    for extra in ([], ['--user']):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', *extra, *miss])
        miss = _missing()
        if not miss:
            break
if miss:
    raise RuntimeError(
        '패키지를 설치하지 못했습니다: ' + ', '.join(miss) + '\n'
        '팀 venv 커널을 쓰세요:\n'
        '  cd ~/ailab_final && source venv/bin/activate && '
        'python -m ipykernel install --user --name abide --display-name "abide venv"\n'
        '그다음 Jupyter에서 Kernel → Change kernel → "abide venv"를 고르고 이 셀부터 다시 실행하세요.')
import numpy, pandas, sklearn, matplotlib
print('OK  numpy', numpy.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__,
      '| matplotlib', matplotlib.__version__)
"""

# 각 분석 셀 첫 줄: 준비 셀을 안 돌렸으면 무엇을 해야 하는지 알려 준다
GUARD = ("if 'READY' not in globals():\n"
         "    raise RuntimeError('먼저 위의 [0. 실행 환경 점검] 셀과 [1. 준비] 셀을 실행하세요. "
         "그 뒤로는 어떤 셀이든 어떤 순서로 실행해도 됩니다.')\n")

DATA_CANDIDATES = (
    "[os.environ.get('ABIDE_CSV', ''), './abide.csv', 'data/abide.csv', 'data_option3/abide.csv',\n"
    "          '../data/abide.csv', '../data_option3/abide.csv', os.path.expanduser('~/ailab_final/data/abide.csv'),\n"
    "          os.path.expanduser('~/ailab_final/data_option3/abide.csv')]"
)

# Jupyter에서 직접 돌릴 때(로그인 노드 등) CPU를 너무 많이 쓰지 않도록 상한을 둔다
NJOBS_CODE = (
    "N_JOBS = int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or min(os.cpu_count() or 1, int(os.environ.get('NB_MAX_JOBS', 8)))"
)
