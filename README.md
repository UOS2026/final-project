# 최종 프로젝트 제출 파일 (Option 3, ABIDE)

인공지능실습 (40180-01) 최종 프로젝트. 팀원: 김명준, 김동윤, 조명희, 박소연.
제출 마감은 2026-12-10 14:00이고, 제출 형식은 보고서(PDF)와 소스 코드를 묶은 zip 하나다.

## 구성

| 폴더 | 내용 |
|---|---|
| `report/` | 보고서 LaTeX 원본 (CVPR 양식). `main_en.tex`는 영어판, `main_ko.tex`는 한국어판이다. **PDF는 아직 없다.** Overleaf에서 컴파일한 뒤 이 폴더에 넣는다 |
| `code/` | 소스 코드 (`.py`, `.ipynb`, 실행 스크립트 `.sh`, `.sbatch`). 데이터셋과 결과 파일은 넣지 않았다 |
| `code/SOURCES.txt` | 파일마다 어느 브랜치에서 가져왔는지 적은 목록 |
| `code/requirements.txt` | 파이썬 패키지 목록 |

## 코드 안내

| 위치 | 내용 |
|---|---|
| `code/course_notebook/Medical_Classification.ipynb` | 수업에서 받은 기준선 노트북 |
| `code/scripts/abide_lab.py` | 데이터 읽기, 분할(`random_split`), 공통 함수 |
| `code/scripts/leakfree.py` | 누수 제거 입력을 만드는 규칙 |
| `code/scripts/run_leak_max.py` | 누수 사다리 (validation AUROC 1.000) |
| `code/scripts/reproduce_sth.py`, `code/scripts/nb_builders/sth_lib.py` | 최종 모델 S+T+H 재현 |
| `code/scripts/run_typical_dist.py` | 라벨 없는 전형성 거리 |
| `code/scripts/` 나머지 | 단계별 실험, 기관 고려 트리, 경로 분해, PCF / PC-GLM, ABIDE II 준비와 확인, 최종 테스트 |
| `code/notebooks/` | 일반화 분석과 Fightin' Words 노트북 (조명희) |
| `code/repro/` | 논문 재현 코드 |
| `code/ubai/` | 학교 클러스터 실행 스크립트 |
| `code/ABIDE_progress_analysis.ipynb` | 진행 보고서의 분석 노트북 |

데이터(`abide.csv`, ABIDE II 표현형 파일)는 제출 규정에 따라 넣지 않았다. 스크립트는 `data_option3/abide.csv`가 있다고 가정한다.

## 제출 전에 할 일

1. `report/`를 Overleaf에 올려 컴파일한다(XeLaTeX). 본문이 참고문헌 앞까지 6쪽 이내인지 확인한다.
2. 만든 PDF를 `report/`에 넣는다.
3. `report/`의 PDF와 `code/`를 zip 하나로 묶어 제출한다.

전체 작업 기록(결과, 노트, 데이터 포함)은 같은 저장소의 `soyeon`, `myeonghee`, `dongyun`, `kmj` 브랜치에 있다.
