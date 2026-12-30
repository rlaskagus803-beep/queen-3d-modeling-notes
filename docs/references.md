# 참고 저장소와 이용 조건

2026-12-30 기준입니다. 이용 조건은 바뀔 수 있으니 쓰기 전에 원래 저장소를 다시 확인하세요. 파일 링크는 확인한 시점의 커밋에 고정했습니다.

| 저장소 | 종류 | 이용 조건 요약 |
| --- | --- | --- |
| [AstraEffort](https://github.com/octopus7/AstraEffort) | 코드와 Blender로 만든 캐릭터, 동작 모음 | 최상위에 라이선스 파일이 없음. 가져다 쓰려면 제작자에게 확인 |
| [seohyun](https://github.com/youngbin201/seohyun) | 캐릭터 완성 모델과 제작 코드 | 모델은 상업 이용과 개조 가능, 재배포와 판매 불가. 코드는 허락 필요 |
| [SD Character Builder for Godot](https://github.com/escon1004/sd-character-builder-godot) | Godot용 SD 캐릭터 제작 도구 | 자체 라이선스. 만든 캐릭터는 상업 이용 가능, 도구 판매 불가 |
| [SynthDive](https://github.com/zaffre001/synthdive) | 게임 음악과 효과음 생성 도구 | MIT. 3D 모델링 도구는 아님 |

네 저장소 모두에서 Pixal3D 작업 절차는 찾지 못했습니다.

## AstraEffort

목 구조, 표정, 비교 검수 방식에 참고할 만합니다.

- 목: [figure.py](https://github.com/octopus7/AstraEffort/blob/938a5ca0/Astra63/Princess/tools/figure.py#L80)는 목과 어깨를 한 메시로 만들고, 목 폭을 거의 일정하게 유지하다가 옷깃 아래에서 벌립니다. [midnight.py](https://github.com/octopus7/AstraEffort/blob/938a5ca0/Astra63/Princess/tools/midnight.py#L371)는 세운 옷깃을 별도 부품으로 씌웁니다.
- 허리: [rose.py](https://github.com/octopus7/AstraEffort/blob/938a5ca0/Astra63/Princess/tools/rose.py#L209)는 높이별 폭과 깊이 표 하나로 몸판과 장식의 자리를 정합니다.
- 표정: [portrait.py](https://github.com/octopus7/AstraEffort/blob/938a5ca0/Astra63/Princess/tools/portrait.py#L168)에 눈 감기와 웃기 변형이 있습니다. [Maid](https://github.com/octopus7/AstraEffort/tree/938a5ca0/Astra62/Maid)는 눈알, 눈꺼풀, 입안을 나눈 예입니다.
- 색: [shading.py](https://github.com/octopus7/AstraEffort/blob/938a5ca0/Astra63/Princess/tools/shading.py)는 16방향으로 가려진 정도를 계산해 정점색으로 넣습니다.
- 검수: [COMPARISON.md](https://github.com/octopus7/AstraEffort/blob/938a5ca0/Astra63/CharacterModel/COMPARISON.md)는 같은 카메라로 회차를 비교하고 남은 문제를 적습니다.
- 동작: [MotionLab](https://github.com/octopus7/AstraEffort/tree/938a5ca0/Astra63/MotionLab)은 동작 모음입니다.

## seohyun

표정, 목의 색 연결, 옷과 몸의 간격 처리에 참고할 만합니다.

- 표정: [facerig2.py](https://github.com/youngbin201/seohyun/blob/9e5a1af/src/model/facerig2.py#L45)는 눈꺼풀과 입술 테두리를 정해 둔 곡선으로 옮기고 주변 피부가 따라오게 합니다.
- 목: [tex_skin.py](https://github.com/youngbin201/seohyun/blob/9e5a1af/src/model/tex_skin.py#L61)는 얼굴색과 몸색을 한 줄에서 끊지 않고 목의 일정 구간에서 섞습니다.
- 옷: [lower.py](https://github.com/youngbin201/seohyun/blob/9e5a1af/src/model/lower.py#L80)는 몸에 너무 가까운 천을 바깥으로 밀어냅니다.
- 색: [ao.py](https://github.com/youngbin201/seohyun/blob/9e5a1af/src/model/ao.py)는 가려진 정도를 광선으로 계산합니다.

이용 조건은 대상에 따라 다릅니다. 완성 모델에는 [이용약관](https://github.com/youngbin201/seohyun/blob/9e5a1af/export/TERMS.txt)이 적용됩니다. 제작 코드(`src/`)와 웹 뷰어는 [README](https://github.com/youngbin201/seohyun/blob/9e5a1af/README.md)에 따라 허락 없이 쓰거나 재배포할 수 없습니다.

## SD Character Builder for Godot

Godot 4.8용 무료 SD 캐릭터 제작 도구입니다. 부품을 조합해 캐릭터를 만들고 GLB로 내보냅니다.

- 모든 부품이 뼈대 하나를 공유하고, 옷이 체형 조절을 따라갑니다. 부품을 나눠 만드는 캐릭터의 구조를 볼 때 참고할 만합니다.
- 모자 밑의 머리카락과 옷에 가려진 피부를 처리하는 방식도 볼 수 있습니다.
- 만든 캐릭터는 출처 표시 없이 상업적으로 쓸 수 있습니다. 도구를 게임에 넣으려면 이름을 표시해야 합니다. 도구 자체는 팔 수 없고, 고친 도구와 부품의 배포에는 추가 조건이 있습니다. 전체 조건은 [LICENSE_ko.md](https://github.com/escon1004/sd-character-builder-godot/blob/9bc9e68/LICENSE_ko.md)에 있습니다.

## SynthDive

악보 데이터를 WAV로 만드는 Python 도구입니다. 캐릭터를 게임에 넣은 뒤 음악과 효과음을 만들 때 쓸 수 있습니다. 코드는 [MIT 라이선스](https://github.com/zaffre001/synthdive/blob/455633a/LICENSE)입니다. 녹음 소재에는 출처 표시가 필요한 것이 있으므로 [CREDITS.md](https://github.com/zaffre001/synthdive/blob/455633a/docs/assets/demos/CREDITS.md)도 확인하세요.

## 관련 글

- [디시인사이드 모델링 공유 글](https://gall.dcinside.com/mgallery/board/view/?id=aidevelop&no=16355): seohyun 저장소를 소개한 2026-12-30 글입니다. 글쓴이가 저장소 제작자인지는 확인하지 못했습니다. 이용 조건은 저장소의 약관을 기준으로 보세요.
