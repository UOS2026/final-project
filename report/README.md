# 최종 보고서 초안 (2026-12-08)

Claude가 네 브랜치(soyeon, dongyun, myeonghee, kmj)의 노트와 커밋 기록으로 쓴 초안이다. 팀이 검토하고 고쳐야 한다.

| 파일 | 내용 |
|---|---|
| `main_en.tex` | 영어판. 본문은 `body_en.tex` |
| `main_ko.tex` | 한국어판. 본문은 `body_ko.tex`. 구성과 수치는 영어판과 같다. 캡션 이름(표, 그림), 참고문헌 제목, 초록 제목도 한국어로 바꾼다 |
| `preamble.tex` | 공통 설정 (CVPR 양식: `cvpr.sty`, `ieeenat_fullname.bst`) |
| `appendix.tex` | 공통 부록 A–C: 모든 시도 표, 심은 누수 실험, ABIDE II 점검. 표 항목은 `\bi{영어}{한국어}`로 두 언어를 함께 적었다 |
| `appendix_more.tex` | 공통 부록 D–J: 누수 연구 전체 표(누수 사다리 포함), 테스트 전체 표(기존 방법 23개 포함), 작은 모델이 이기는 이유, 기관 연구, 최종 모델 평가, 11월 작업, 문헌 확인. 설명 문장과 표 항목을 모두 `\bi{영어}{한국어}`로 두 언어를 함께 적었다 |
| `appendix_abide2ext.tex` | 공통 부록 K: ABIDE II 외부 테스트. `results/final_test/abide2_external_summary.csv`(3568202)에서 옮겼다 |
| `appendix_formulas.tex` | 공통 부록 L: 수식. 분기 이득 안의 기관 항, 우연 보정($E_0$)의 유도, 경로 분해 항등식, PCF와 PC-GLM의 식. 식은 두 언어가 같이 쓰고 설명만 `\bi{영어}{한국어}`다. `python scripts/check_appendix_formulas.py`가 합성 데이터로 검산한다(12-08, 14개 항목 통과) |
| `leak_ladder_test.tex` | 누수 사다리의 테스트 결과. `results/final_test/leak_ladder_test_summary.csv`(c30911d)에서 채웠다 |
| `test_numbers.tex` | 본문 결과표에서 우리 모델의 테스트 칸. `results/final_test/final_test_summary.csv`에서 채웠다. 기존 방법의 테스트 칸은 본문 파일에 직접 적었다 |
| `main.bib` | 참고문헌 59개. 링크는 2026-12-08에 모두 확인했다 |
| `figures/` | 학습 곡선 그림. 영어판은 `fig_nm_learning_curve.pdf`, 한국어판은 `fig_nm_learning_curve_ko.pdf`를 쓴다. 한국어 그림은 `python scripts/plot_nm_learning_curve.py ko`로 만든다 |

## 한국어판에서 영어로 남는 것

한국어판은 본문, 부록 문장, 부록 표 항목, 그림 글자가 모두 한국어다. 다음은 영어 그대로 둔다.

- 모델, 방법, 데이터 열, 기관의 이름 (CatBoost, PCF, VIQ, UCLA\_1 등)
- 본문과 같은 용어: validation, val, test, seed, AUROC, out-of-fold
- 참고문헌 목록 (논문의 원래 제목)

## 본문 구성

1. 서론
2. 데이터셋과 누수 연구: 관찰(validation AUROC 1.000) → 데이터셋의 문제(측정 과정이 진단을 따라간다) → 누수 제거와 측정
3. 관련 연구
4. 방법
5. 실험 결과: 모델 비교, 한계의 원인, 기관과 ABIDE II, 최종 모델 평가
6. 논의
7. 결론, 개별 기여

## 컴파일

Overleaf에 이 폴더를 통째로 올리고 `main_en.tex` 또는 `main_ko.tex`를 컴파일한다.

1. 왼쪽 위 Menu → Main document에서 컴파일할 파일(`main_ko.tex` 또는 `main_en.tex`)을 고른다.
2. Menu → Compiler는 pdfLaTeX(기본값)로 둔다. 한글은 kotex가 처리한다. 무료 요금제는 컴파일 시간 제한이 짧아서 가벼운 pdfLaTeX가 유리하다.
3. XeLaTeX로도 컴파일된다. 한글 글꼴은 `preamble.tex`가 Noto Serif CJK KR, NanumMyeongjo, UnBatang, Batang 가운데 있는 것을 고른다. 글꼴은 더 좋지만 느리다.
4. 시간 초과(timeout)가 나오면 Recompile을 한두 번 더 누른다. 앞 단계의 중간 파일이 남아 있어 다음 번에는 짧게 끝날 수 있다.

## 확인한 것

- **테스트 수치.** 모두 채웠다. ABIDE I 테스트 판독 19개, 누수 사다리, 비교군 기준선 18개(c804d39), ABIDE II 외부 테스트(3568202)다. 모델마다 한 번만 채점했다. T와 H 단독은 ABIDE I 테스트 값이 없다(validation과 ABIDE II만 있다).
- **참고문헌 링크.** 59개의 DOI, arXiv, URL이 모두 살아 있고 등록 제목이 일치한다. 재현한 논문 4편의 서지는 arXiv 기록으로 고쳤다. 책 2권과 책의 장 1개는 그대로 둔다.

## 아직 확인하지 않은 것

- **이 PC에서는 컴파일하지 않았다.** 이 PC에 LaTeX가 없다. 괄호와 인용 키만 스크립트로 확인했다.
  - 영어판: 팀 검토(12-08)에서 44e08e4 시점의 `main_en.tex`가 pdfLaTeX로 오류 없이 19쪽으로 컴파일됐고, 본문과 개별 기여가 6쪽 안에 들어간다고 보고했다. 그 뒤 검토 의견을 반영하면서 영어 본문이 약 40단어(4,160 → 4,200) 늘었다. 6쪽 제한은 다시 컴파일해서 확인해야 한다.
  - 한국어판: 아직 아무도 컴파일하지 않았다. 부록 표 항목 약 520칸의 `\bi{영어}{한국어}`, `main_ko.tex`의 한국어 고정 문구(표, 그림, 참고문헌, 초록), `preamble.tex`의 한글 글꼴 선택이 확인 대상이다.
  - 부록 D.1의 점검 표는 영어판에서 오른쪽 여백을 약 1.7cm 넘었다. 셋째 열을 줄이고 둘째 열 제목을 짧게 했다. 들어가는지는 컴파일로 확인해야 한다.
- **수치의 출처.** 테스트 수치는 결과 파일과 대조했다. 그 밖의 본문 수치는 `results/*.md`와 팀원 브랜치의 노트에서 옮겼다. 노트 42개는 보조 에이전트가 읽어 정리한 것을 옮겼으므로, 제출 전에 표의 수치를 노트와 한 번 대조해야 한다.
- **참고문헌의 내용.** 링크와 제목만 확인했다. 본문이 각 논문에 붙인 설명이 원문과 맞는지는 대조하지 않았다. 팀 문헌 노트에 나온 다른 논문(후보 426편)은 아직 참고문헌에 넣지 않았다.
- **개별 기여.** 저장소의 커밋 기록만 보고 썼다. 김명준의 "보고서 작성과 규칙 점검"은 진행 보고서의 계획에서 가져온 것이다. 각자 확인해야 한다.
- **부록 L(수식).** 12-08에 추가했다. 식은 `scripts/check_appendix_formulas.py`와 두 스크립트의 `--selftest`로 검산했다. 컴파일은 하지 않았다. 식 번호, `cases`와 `align` 환경, 본문 6쪽 제한(본문에 "수식: 부록 L" 한 구절을 더했다)을 컴파일로 확인해야 한다.
