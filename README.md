# 3D 캐릭터 모델링 작업 노트

그림 한 장에서 3D 캐릭터를 만든 과정, 실패, 고친 방법을 모았습니다. Pixal3D로 부품을 뽑고 Blender에서 조립하고 마감하는 작업이 중심입니다.

![아스트라의 첫 표현판과 앞서 만든 세 판](images/왕비님_아스트라와_세시안_비교_화면.jpg)

## 어디부터 볼까

| 하고 싶은 것 | 볼 것 |
| --- | --- |
| 짧게 핵심만 보기 | [핵심본](guide/핵심본.md) |
| 순서와 값을 자세히 보기 | [80쪽 PDF](guide/3D작업_AI전달용_80쪽_공개본.pdf) |
| AI에게 글로 넘기기 | [80쪽 텍스트](guide/3D작업_AI전달용_80쪽_공개본.txt) |
| 72쪽본에서 빠진 값 찾기 | [개정 제안서](guide/72쪽본_개정_제안서.md) |
| 실패에서 배운 것 | [재현 시험에서 배운 것](docs/lessons.md) |
| 참고한 다른 저장소 | [참고 저장소와 이용 조건](docs/references.md) |

80쪽 PDF는 72쪽본에 아스트라(Codex) 시험 기록 8쪽을 붙인 것입니다. 이용 근거를 확인하지 못한 캐릭터 한 명의 내용은 뺐습니다.

## 기록

| 폴더 | 내용 | 판정 |
| --- | --- | --- |
| [records/claude](records/claude) | 반통짜와 파츠판의 판별 기록 | 파츠판은 v4에서 마무리 |
| [records/astra](records/astra) | 아스트라(Codex)가 정리본을 따라 만든 시험 | J판 불합격. 이후 판도 승인 기록 없음 |
| [records/neck](records/neck) | J판의 목과 부츠를 고친 수정본 E, F | 최종 승인 전 |
| [records/finish](records/finish) | K판의 색과 재질 마감 | 최종 승인 전 |
| [records/one-image-test](records/one-image-test) | 원화 한 장만으로 만든 시험 | 자체 평가. 목과 허리 불합격 |
| [records/one-vs-three-views](records/one-vs-three-views) | 그림 한 장과 세 장을 넣은 비교 | 옆과 뒤는 세 장이 나음. 시드 하나로 비교 |
| [records/face-wip](records/face-wip) | 눈과 입 표정 작업 | 중단 |

사진은 [images](images)에 있습니다. `images/astra`의 S는 첫 표현판, D와 J부터 M까지는 판 이름이고, 숫자는 보는 각도입니다.

## 스크립트

작업할 때 쓴 그대로 옮긴 기록용 코드입니다. 이 저장소만으로는 실행되지 않습니다. 입력 모델과 그림이 없고, 경로가 작업한 PC에 맞춰져 있습니다. 사용자 폴더 이름은 `USER`로 바꿨습니다.

- [scripts/claude](scripts/claude): 반통짜와 파츠판. 순서는 `records/claude/왕비님_버전기록.md`에 있습니다.
- [scripts/astra](scripts/astra): 아스트라 시험
- [scripts/claude-neck](scripts/claude-neck), [scripts/claude-finish](scripts/claude-finish): 목과 부츠 수정, 색 마감

## 읽기 전에

- 수치는 대부분 캐릭터 한 명의 것입니다. 다른 캐릭터에는 그대로 맞지 않습니다.
- 기록에 나오는 파일 가운데 모델(GLB, Blender)과 원본 부품 그림은 용량이 커서 넣지 않았습니다.
- 다른 사람의 코드와 모델은 넣지 않고 링크만 걸었습니다.
- AI 도구(Claude, Codex, ChatGPT)의 도움을 받아 작업하고 정리했습니다.

## 이용 조건

이 저장소의 글, 사진, 스크립트는 [MIT 라이선스](LICENSE)로 공개합니다. 저작권 표시와 라이선스 문구를 함께 남기면 상업적으로도 쓰고, 고치고, 다시 배포할 수 있습니다.

다음은 MIT에 포함되지 않습니다.

- 80쪽 PDF에 나오는 AI 친구들 캐릭터(바텐짱, 클쨩, 짚쨩, 딥쨩, 잼쨩)의 바탕 디자인. 다른 사람이 그린 것이며, 허락 범위를 확인하지 못했습니다.
- 작업에 쓴 도구와 모델, 링크로 연결한 다른 저장소. 각각의 이용 조건을 따릅니다. 도구별 조건은 80쪽 PDF의 부록 5에 있습니다.
