# 최종 보고서 초안 (2026-12-08)

Claude가 네 브랜치(soyeon, dongyun, myeonghee, kmj)의 노트와 커밋 기록으로 쓴 초안이다. 팀이 검토하고 고쳐야 한다.

| 파일 | 내용 |
|---|---|
| `main_en.tex` | 영어판. 본문은 `body_en.tex` |
| `main_ko.tex` | 한국어판. 본문은 `body_ko.tex`. 구성과 수치는 영어판과 같다 |
| `preamble.tex` | 공통 설정 (CVPR 양식: `cvpr.sty`, `ieeenat_fullname.bst`) |
| `appendix.tex` | 공통 부록: 모든 시도 표, 심은 누수 실험, ABIDE II 점검 (표 항목은 영어) |
| `test_numbers.tex` | 결과표의 테스트 칸. `results/final_test/final_test_summary.csv`(e07be6e)에서 채웠다 |
| `main.bib` | 참고문헌 59개 (진행 보고서 16 + 조명희 검증 목록 19 + 새로 넣은 24) |

## 컴파일

Overleaf에 이 폴더를 통째로 올리고 `main_en.tex` 또는 `main_ko.tex`를 컴파일한다. 한국어판은 XeLaTeX를 권한다.

## 아직 확인하지 않은 것

- **컴파일을 하지 않았다.** 이 PC에 LaTeX가 없다. 괄호와 인용 키만 스크립트로 확인했다. 본문 6쪽 제한은 컴파일해서 확인해야 한다. 영어 본문은 약 3,300단어다.
- **테스트 수치.** 로컬 모델 13개는 채웠다. T와 H 단독, UBAI 모델 6개(TabPFN, FT-Transformer, GRAPE, MLP, 앙상블 2개)는 아직 없다.
- **수치의 출처.** 본문 수치는 `results/*.md`와 팀원 브랜치의 노트에서 옮겼다. 노트 42개는 보조 에이전트가 읽어 정리한 것을 옮겼으므로, 제출 전에 표의 수치를 노트와 한 번 대조해야 한다.
- **참고문헌.** 새로 넣은 24개는 원문과 대조하지 않았다. 재현한 논문 4편(`iicn2026`, `diffjoint2026`, `gnnmim2026`, `augmask2026`)은 저자와 제목이 노트에 적힌 수준이라 서지를 다시 확인해야 한다. kmj 브랜치의 문헌 노트와 `lit_autism_note.md`의 문헌은 아직 넣지 않았다.
- **개별 기여.** 저장소의 커밋 기록만 보고 썼다. 김명준의 "보고서 작성과 규칙 점검"은 진행 보고서의 계획에서 가져온 것이다. 각자 확인해야 한다.
- **분기 이득 안의 기관 항.** 본문에는 벌점의 형태만 적었다. 닫힌 식 전체는 `results/hg_boost_note.md`, `cc_trees_note.md`에 있다.
