# 최종 프로젝트 제출 파일 (Option 3, ABIDE)

인공지능실습 (40180-01) 최종 프로젝트. 팀원: 김명준, 김동윤, 조명희, 박소연.

## 구성

| 파일 | 내용 |
|---|---|
| `report/final_report_en.pdf` | 보고서 (영어, 25쪽. 본문과 개별 기여는 6쪽에서 끝난다) |
| `report/` 나머지 | 보고서 LaTeX 원본 (CVPR 양식) |
| `code/` | 제출하는 최종 모델(S+T+R+H)의 코드 |

## 코드

이 브랜치에는 최종 모델 하나의 코드만 두었다. 보고서의 S+T+R+H이고, 코드와 출력에서는 S+T+H라고 부른다 (R은 포레스트 `rf`).

| 파일 | 내용 |
|---|---|
| `code/scripts/nb_builders/sth_lib.py` | 모델 본체. 누수 제거 규칙(`sth_detect_cells`, `sth_leakfree_df`), S: 2차식 GLM 12개 변형의 평균(`sth_glm_avg`), T: 패턴 부분모델(`sth_pattern`), R: 랜덤 포레스트(`sth_rf`), H: 기관 계층 가우시안 모델(`sth_hier`) |
| `code/scripts/reproduce_sth.py` | 실행 스크립트. 네 점수를 같은 가중치로 순위 평균하고, 피험자 단위 판독과 수업 기준선(0 채움 + MLP)도 같이 낸다 |
| `code/requirements.txt` | 파이썬 패키지 목록 |

실행:

```
pip install -r code/requirements.txt
python code/scripts/reproduce_sth.py --data path/to/abide.csv
```

- 데이터(`abide.csv`)는 제출 규정에 따라 넣지 않았다. 수업에서 받은 파일을 `--data`로 준다.
- 분할은 수업 노트북의 `random_split` (seed 0-4)이다. 모든 것은 학습 행으로만 맞추고, 이 스크립트는 테스트 행을 쓰지 않는다.
- 8코어에서 5분쯤 걸린다. `--seeds 0`으로 seed 하나만 돌릴 수 있다.
- 기대값: 순위 평균 validation AUROC .685, 피험자 단위 .683 (정확도 .627), 기준선 .564.
  seed별 값이 스크립트 안 `EXPECTED`에 있고, 실행이 끝나면 그 값과 비교한다.
  scikit-learn 버전이 다르면 셋째 자리에서 조금 달라질 수 있다.

## 나머지 코드

보고서의 다른 실험(누수 사다리, 비교 방법 23개, 기관 분석, ABIDE II, 최종 테스트 채점, 팀원별 분석)의 코드와
결과 파일은 같은 저장소의 `soyeon`, `myeonghee`, `dongyun`, `kmj` 브랜치에 있다.
테스트 점수는 `soyeon` 브랜치의 `scripts/run_final_test.py`로 한 번만 채점했다.
