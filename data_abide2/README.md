# ABIDE II 표현형 데이터 (부록용, 2026-12-05 내려받음)

ABIDE II는 ABIDE I과 다른 피험자를 모은 두 번째 공개 자료이다. 교수님이 일반화를 강조하는 부록에 써도 된다고 했다. 여기에는 표와 품질 지표만 있고 MRI 영상은 없다.
**아직 모델 학습이나 평가는 하지 않았다. ABIDE I 테스트도 채점하지 않았다.**

## 파일

| 파일 | 크기 (B) | sha256 | 출처 |
|---|---|---|---|
| `phenotypic/ABIDEII_Composite_Phenotypic.csv` | 561,572 | `537e5411…e219e06f6` | https://www.nitrc.org/frs/downloadlink.php/9108 (NITRC 로그인과 이메일 수집 동의 필요. 사용자가 직접 받음. 원본은 `final/appendix/`에도 있음) |
| `quality_metrics/ABIDEII_MRI_Quality_Metrics.zip` | 196,277 | `83325778…456055b7` | https://fcon_1000.projects.nitrc.org/indi/abide/ABIDEII_MRI_Quality_Metrics.zip (공개, 2016-11-20) |
| `quality_metrics_unzipped/…/anat_qap.csv` | 215,210 | `fec87681…a81600035` | 위 zip |
| `quality_metrics_unzipped/…/functional_qap.csv` | 348,773 | `fbde7644…34a57667` | 위 zip |
| `quality_metrics_unzipped/…/dti_qap.csv` | 85,679 | `1a6f18ea…54a0974` | 위 zip |
| `legend/ABIDEII_Data_Legend.pdf` | 493,967 | `29e5975f…36251fa8` | https://fcon_1000.projects.nitrc.org/indi/abide/ABIDEII_Data_Legend.pdf (공개, 열 347개 설명) |
| `column_map_abide1_to_abide2.csv` | 2,819 | `81519919…1600035` | 노트북 입력 49열의 대응표 (직접 만듦) |

읽을 때 주의:
- 표현형 CSV는 UTF-8이 아니다. `encoding='latin-1'`로 읽는다. 한 칸에 줄바꿈 없는 공백(0xA0)이 있다.
- 첫 줄의 `AGE_AT_SCAN ` 열 이름 끝에 공백이 있다. 열 이름을 strip 한다.
- 결측은 빈 칸이다(ABIDE I의 `-9999`가 아님).

## 구성

- 피험자 1,114명, 사이트 19곳, ASD 521명 / TC 593명. ABIDE II 홈페이지 숫자와 같다.
- 2017년에 추가된 Stanford(`SU_2`)와 Miami(`U_MIA_1`)도 들어 있다.
- 나이 5.1–64세, 중앙값 11.5세(ABIDE I은 14.7세). 12세 미만이 596명으로 절반이 넘는다.
- 여성 258명(23 %). ABIDE I은 15 %이다.

| 사이트 | ASD | TC | 합계 |
|---|---|---|---|
| KKI_1 | 56 | 155 | 211 |
| GU_1 | 51 | 55 | 106 |
| OHSU_1 | 37 | 56 | 93 |
| NYU_1 | 48 | 30 | 78 |
| OILH_2 | 24 | 35 | 59 |
| BNI_1 | 29 | 29 | 58 |
| SDSU_1 | 33 | 25 | 58 |
| IP_1 | 22 | 34 | 56 |
| EMC_1 | 27 | 27 | 54 |
| TCD_1 | 21 | 21 | 42 |
| SU_2 | 21 | 21 | 42 |
| IU_1 | 20 | 20 | 40 |
| ETH_1 | 13 | 24 | 37 |
| USM_1 | 17 | 16 | 33 |
| UCD_1 | 18 | 14 | 32 |
| UCLA_1 | 16 | 16 | 32 |
| KUL_3 | 28 | 0 | 28 |
| U_MIA_1 | 13 | 15 | 28 |
| NYU_2 | 27 | 0 | 27 |

- **KUL_3와 NYU_2는 ASD만 있다.** 이 두 사이트에서는 사이트 정보가 곧 진단이므로 사이트 원-핫을 입력으로 쓰면 누수다. 사이트별 AUROC도 계산할 수 없다.
- 품질 지표 zip은 사이트 이름을 `ONRC_2`로 적는다. 표현형 파일의 `OILH_2`와 같은 곳이다(SUB_ID로 59명 모두 연결됨).

## ABIDE I과 겹치는 피험자

- 표현형 파일의 SUB_ID 범위는 28675–30256이고, ABIDE I(50002–51607)과 **겹치는 SUB_ID는 0명**이다.
- 재방문 컬렉션 `UCLA_Long`(21명)과 `UPSM_Long`(17명)은 ABIDE I SUB_ID를 그대로 쓰는데, 이 표현형 파일에는 들어 있지 않다. 별도 파일(`ABIDE II - Longitudinal Composite Phenotypic File`, downloadlink 9109)에 있고, 그 파일은 받지 않았다.
- 품질 지표 zip에는 이 38명이 들어 있다(표현형 파일에 없는 품질 지표 피험자 38명이 정확히 이들이다). 이 38명은 일부가 ABIDE I 공식 테스트 행이므로 **어떤 분석에도 쓰지 않는다.** 품질 지표를 붙일 때 ABIDE I SUB_ID를 먼저 걸러 낸다.
- 다른 SUB_ID로 다시 등록된 같은 사람이 있는지는 ID만으로 확인할 수 없다.

## 노트북 입력 49열과의 대응 (`column_map_abide1_to_abide2.csv`)

| 출처 | 열 수 | 내용 |
|---|---|---|
| 표현형 파일, 같은 이름 | 14 | 나이, 손잡이 2개, FIQ/VIQ/PIQ와 검사 종류 3개, `AGE_AT_MPRAGE`, BMI, 사이트, 성별, 눈 상태 |
| 품질 지표 zip | 16 | `anat_*` 6개, `func_*` 10개. 이름이 달라 대응표로 맞춘다 |
| 없음 | 19 | WISC-IV 하위 점수 14개, 평가자 QC 판정 5개 |

결측률 (ABIDE I 1,112명 / ABIDE II 1,114명):

| 열 | ABIDE I | ABIDE II |
|---|---|---|
| FIQ | 6.5 % | 8.9 % |
| VIQ | 17.5 % | 28.3 % |
| PIQ | 16.3 % | 21.7 % |
| HANDEDNESS_CATEGORY | 29.3 % | 2.1 % |
| HANDEDNESS_SCORES | 67.3 % | 42.5 % |
| BMI | 91.5 % | 87.0 % |
| AGE_AT_MPRAGE | 91.0 % | 100 % |
| `anat_*` | 1.2 % | 6.3 % (SU_2, U_MIA_1에 품질 지표 없음) |
| `func_*` | 1.2 % | 6.4 % |

- VIQ·PIQ는 사이트 통째로 없는 곳이 있다: BNI_1, OHSU_1, OILH_2는 FIQ만 있다. EMC_1은 FIQ와 VIQ가 없고 PIQ만 있다. IP_1은 FIQ 55 %, VIQ 66 %가 없다.

값 표기가 달라 변환이 필요한 열:
- `HANDEDNESS_CATEGORY`: ABIDE II는 1/2/3(오른/왼/혼합), ABIDE I은 R/L/Ambi/Mixed 문자.
- `EYE_STATUS_AT_SCAN`: 설명서는 1=open, 2=closed인데 값 0이 70명 있다. 뜻을 모른다.
- IQ 검사 종류: 이름 표기가 다르다(예: `WISC-IV` 대 `WISC_IV_FULL`, `Raven` 대 `Ravens`). 현재 leak-free 설정은 검사 종류 열을 빼므로 영향이 적다.

품질 지표 척도 (중앙값, ABIDE I 열 / ABIDE II 열):
- 비슷함: `func_mean_fd` .083 / `mFD` .092, `func_perc_fd` 4.97 / 5.81, `func_dvars` 1.08 / 1.12, `anat_snr` 15.6 / 15.5, `anat_fwhm`, `func_fwhm`, `func_efc`, `func_outlier`, `func_num_fd`, `func_gsr`.
- 다름: `anat_efc` 1.68 / .43, `anat_fber` 10.3 / 801, `func_fber` 87.7 / 31.8, `func_quality` .010 / .051. 계산 방식이 달라 보이므로 그대로 합치면 안 된다. 전처리에서 비운다.
- 옮겨 감: `anat_cnr` 11.0 / 7.5, `anat_qi1` .061 / .103. 같은 척도로 보고 남겼다. 분위수 비교는 `prepared/qc_scale_check.csv`에 있다.
- 한 피험자에 영상이 여러 개다(구조 92명, 기능 215명이 2행 이상). 전처리에서 가장 이른 세션의 첫 영상을 쓴다.

## 쓰면 안 되는 열

ABIDE I과 같은 이유로 진단 도구와 진단 결과는 입력으로 쓰지 않는다: `PDD_DSM_IV_TR`, `ASD_DSM_5`, ADI-R(63열), ADOS(11), SRS(15), SCQ, AQ, Vineland(18), 약물, 동반 진단.
ABIDE II에는 ABIDE I에 없던 증상 척도가 많다: RBS-R(반복 행동), CSI·CASI(`*_AUTISTIC_*`, `*_ASPERGER_*` 포함), CBCL(`PERVASIVE` 포함), BRIEF, MASC, BASC-2, CPRS, CELF 등. 이들도 측정 여부나 값이 진단에 따라 달라질 수 있으니 입력에서 뺀다.

## 누수 점검 (2026-12-05)

자세한 내용은 `results/abide2_leakage_note.md`, 코드는 `scripts/abide2_leak_audit.py`, 출력은 `results/abide2_leak_audit/`에 있다. 진단 모델은 학습하지도 평가하지도 않았다.

- **행 순서와 SUB_ID는 쓰면 안 된다.** 파일이 사이트별, 진단별로 정렬돼 있어 행 번호만으로 AUROC .972가 나온다. SUB_ID만으로도 .836이고, 7개 사이트는 사이트 안에서 .90 이상이다. 읽은 뒤 행을 섞는다.
- 진단 도구와 증상 척도 332개 열은 측정 여부나 값이 진단을 가른다(ADOS 측정 여부 .927, SRS 값 .980 등). 입력에서 뺀다.
- KUL_3와 NYU_2는 ASD만 있고, 나머지 사이트의 ASD 비율도 27–62 %로 다르다. 사이트만으로 .626이다. 결과는 전체 AUROC와 사이트 안 AUROC를 함께 적는다.
- IQ 검사 종류는 진단에 따라 갈린다(GU_1의 WISC-IV: ASD 13 / TC 0). 검사 종류 열은 뺀다.
- **IQ 결측이 진단에 치우친 사이트가 있다.** IP_1은 VIQ 결측이 ASD 5 / TC 32, FIQ 결측이 5 / 26이다. GU_1은 PIQ 결측이 14 / 1이다. 완전 독점이 아니어서 ABIDE I의 `leakfree.py` 규칙으로는 걸러지지 않는다.
- 품질 지표 결측은 사이트 단위이고 진단과 무관하다. 집단 평균 대입 흔적은 없다.
- 교란(누수는 아님): 사이트 안에서 FIQ .665, 머리 움직임 .666. 여성 비율 ASD 15 % / TC 31 %. USM_1과 IP_1은 ASD가 7세쯤 어리다.
- `EYE_STATUS_AT_SCAN`의 값 0은 SU_2와 U_MIA_1 전원이다. 결측으로 보면 된다.

## 전처리 결과 (`prepared/`, 2026-12-05)

`scripts/abide2_prep.py`가 만든다. ABIDE II는 평가 전용이므로 여기서 모델에 맞추는 값은 없다. 모델 학습과 평가도 하지 않는다.
실행: `python -I scripts/abide2_prep.py data_abide2 data_option3/abide.csv` (행 섞기 시드 20261205, 다시 실행하면 같은 파일이 나온다)

| 파일 | 내용 |
|---|---|
| `abide2_inputs.csv` | 노트북 입력 49열, 1,114행. **라벨을 쓰지 않는 처리만** 했다. |
| `abide2_inputs_cellblank.csv` | 위 표에서 IP_1의 FIQ·VIQ와 GU_1의 PIQ를 더 비웠다. **ABIDE II 라벨을 보고 정한 처리**다. |
| `abide2_keys.csv` | ROW, SUB_ID, 사이트, 보고용 층. 모델 입력이 아니다. |
| `abide2_labels.csv` | ROW, SUB_ID, DX_GROUP(1 = ASD, 2 = TC). 입력과 따로 둔다. |
| `cells_tested.csv`, `qc_scale_check.csv` | 칸 검정 36개와 품질 지표 척도 비교 |
| `prep_report.json`, `check.txt` | 처리 내역, 파일 sha256, 재점검 결과 |

네 CSV는 행 순서가 같고 `ROW`로 맞춘다.

두 표에 공통인 처리(라벨이 필요 없다):
- SUB_ID를 넣지 않고 행을 섞었다. 행 순서만으로 AUROC가 .972에서 .516이 됐다.
- 진단 도구와 증상 척도 열은 넣지 않았다. 노트북 입력 49열만 있다.
- IQ 검사 종류 3열은 비웠다.
- 값 표기를 ABIDE I에 맞췄다. 손잡이 1/2/3은 R/L/Ambi로, 눈 상태 0은 결측으로 바꿨다.
- `SITE_ID`는 `ABIDEII-` 접두어를 그대로 둔다. ABIDE I에도 `UCLA_1`이 있어서, 접두어를 떼면 다른 자료가 같은 사이트로 읽힌다.
- 품질 지표는 피험자당 가장 이른 세션의 첫 영상을 쓴다(구조 1,043명과 기능 1,037명이 `session_1`, 나머지는 `session_2`). ABIDE I이 보고하는 것과 같은 영상이다.
- 척도가 다른 품질 지표 4열은 비웠다: `anat_efc`, `anat_fber`, `func_fber`, `func_quality`. 기준은 "ABIDE II 중앙값이 ABIDE I의 5–95 % 범위 밖이거나 중앙값 비가 0.5–2 밖"이다.
- `anat_qi1`(중앙값 비 1.69)과 `anat_cnr`(.68)은 기준 안이라 남겼다. 그러나 분포가 옮겨 가 있다. `anat_qi1`은 111명이 ABIDE I 최댓값보다 크다.
- ABIDE II에 없는 19열은 빈 열로 둔다. 그래서 **49열 중 값이 있는 열은 22개, 완전히 빈 열은 27개**다.

칸 비움 규칙(`abide2_inputs_cellblank.csv`만):
- 두 집단이 있는 사이트에서 일부만 결측인 사이트 × 열 36개에 Fisher 정확 검정을 하고 BH-FDR을 적용했다. q < .05인 3개를 사이트 전체에서 비웠다.

| 사이트 | 열 | 결측 ASD / TC | p | 비운 값 |
|---|---|---|---|---|
| IP_1 | VIQ | 5 / 32 | 4e-8 | 19 |
| IP_1 | FIQ | 5 / 26 | 1e-4 | 25 |
| GU_1 | PIQ | 14 / 1 | 1e-4 | 91 |

- `leakfree.py`의 규칙(한 집단 2명 이상, 다른 집단 0명)에 걸리는 칸은 UCLA_1의 FIQ(0 / 2, p .48)뿐이다. 우연 수준이라 비우지 않았고 `cells_tested.csv`에 표시만 했다.
- NYU_1의 손잡이 결측(11 / 1)은 q .17이라 비우지 않았다.

재점검(결측 정보만으로 진단을 맞히는 정도, 진단 모델이 아니다):

| | `abide2_inputs.csv` | `abide2_inputs_cellblank.csv` |
|---|---|---|
| 사이트 안 결측 패턴 vs 순열 기준 | .548 vs .523 (p .001) | .521 vs .517 (p .12) |
| IP_1 안 | .866 vs .612 (p .001) | .566 vs .553 (p .40) |
| GU_1 안 | .630 vs .535 (p .001) | .501 vs .510 (p 1.0) |
| 결측 표시만, 전체 / 두 집단 사이트 | .611 / .576 | .588 / .545 |
| q < .05인 칸 | 3 | 0 |

칸을 비운 뒤 남는 .59는 사이트 기저율이다. 사이트마다 결측 패턴이 다르고 ASD 비율도 다르기 때문이다. 전처리로는 없앨 수 없으므로 사이트 안 AUROC를 함께 적어야 한다.

쓸 때 주의:
- `abide2_prep.load_prepared(폴더)`로 읽는다. 성별과 눈 상태를 정수로 읽어야 더미 열 이름이 ABIDE I과 같아진다.
- `abide_lab.preprocess_v2`는 받은 표 안에서 min-max와 더미 열을 만든다. ABIDE II에는 **ABIDE I에서 구한 min/max와 더미 열**을 써야 한다. 그 평가 코드는 아직 없다.
- ABIDE I 범위 밖의 값이 있다: 나이 27명(6.47세 미만), FIQ 4명, `anat_qi1` 111명 등(`check.txt`).
- IP_1의 PIQ는 TC는 Raven, ASD는 WISC-IV로 잰 값이다. 검사 차이가 값에 남아 있다.
- 민감도 분석용 열(`abide2_keys.csv`): `TWO_GROUP_SITE`(KUL_3·NYU_2는 False), `CELL_FLAGGED_SITE`(IP_1·GU_1, 162명), `STRATUM`(사이트 × IQ 결측 패턴, 34개).
- 손잡이 점수는 SU_2, USM_1, U_MIA_1에서 음수가 없다. 0–100 척도일 수 있는데 확인하지 못했다.

## 아직 안 한 것

- ABIDE I로 학습한 모델을 이 표에 적용하는 평가. 사용자 지시가 있을 때만 한다.
- 재방문 파일(9109)과 사이트별 파일은 받지 않았다.
- 데이터를 GitHub 저장소에 올릴지는 정하지 않았다(INDI 데이터는 NITRC 가입 후 비상업적 연구용으로 쓸 수 있다).
