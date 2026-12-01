# NumPy 2층 신경망 손글씨 숫자 인식 (MNIST)

> 발표 순서: **1. 모델 구조와 학습 루프 → 2. Forward → 3. Loss → 4. Backward → 5. Update → 회고**

---

## 1. 모델 구조와 학습 루프

```text
[Forward]  입력 이미지 (784) ──▶ Affine 1 (128) ──▶ ReLU ──▶ Affine 2 (10) ──▶ 점수 (logits) ──▶ SoftmaxWithLoss ──▶ 손실 (loss)
[Backward] 손실 (loss) ──▶ SoftmaxWithLoss ──▶ Affine 2 ──▶ ReLU ──▶ Affine 1 ──▶ 경사 하강법 (Update)
```

- **학습 파라미터 (4개)**: `W1`, `b1` (은닉층) / `W2`, `b2` (출력층)

```text
[학습 1스텝의 4단계]

1. Forward  : 입력을 앞 층부터 통과시켜 숫자별 점수(logits) 계산
2. Loss     : 점수를 확률로 바꾼 뒤 정답과의 오차(손실) 계산
3. Backward : 순전파 역순으로 각 파라미터의 기울기 계산
4. Update   : 경사 하강법으로 기울기 반대 방향으로 파라미터 수정
```

---

## 2. Forward — 순전파

| 계층 | 역할 | 역전파용 저장 값 |
| :--- | :--- | :--- |
| **Affine** | 입력 × 가중치 + 편향 (선형 변환) | 입력값 `x` |
| **ReLU** | `0` 이하의 값을 `0`으로 차단 (비선형성 부여) | `0` 이하였던 위치 표시 (`mask`) |

- `ReLU`의 비선형성이 있어야 층을 쌓을수록 복잡한 패턴을 학습 가능
- 최종 출력은 확률이 아닌 숫자별 원시 점수 **`logits`**

---

## 3. Loss — 손실 계산

```text
점수 (logits) ──▶ Softmax (확률 변환) ──▶ 정답 확률에 -log ──▶ 배치 평균 = 최종 손실 (loss)
```

- **정답 확률에 `-log`**: 정답 확률이 `1`에 가까우면 손실 `0`, 낮을수록 손실이 커짐
- **배치 평균**: 배치 내 모든 이미지의 손실을 평균 내어 하나의 값으로 반환
- **값 저장**: 다음 역전파에 사용할 **예측 확률**과 **정답**을 저장

---

## 4. Backward — 역전파

| 계층 | 역할 |
| :--- | :--- |
| **SoftmaxWithLoss** | 예측 확률에서 정답 자리만 `1`을 빼고 배치 크기로 나눔 *(정답 점수 ↑, 오답 점수 ↓ 방향)* |
| **Affine** | 가중치 기울기(`dW`), 편향 기울기(`db`), 앞 층 전달 기울기(`dx`) 3가지 계산 |
| **ReLU** | 순전파 때 저장한 `mask`로 `0` 이하였던 위치의 기울기를 `0`으로 차단 |

```text
[Affine 역전파 한눈에 보기]

y = x * W + b
    │   │   └─ 배치 전체 기울기를 모두 더함 ──▶ 편향 기울기 (db)
    │   └───── 저장한 입력값 × 기울기       ──▶ 가중치 기울기 (dW)
    └───────── 가중치 × 기울기              ──▶ 앞 층으로 전달 (dx)
```

---

## 5. Update — 파라미터 갱신 (경사 하강법)

```text
파라미터 -= 학습률 × 기울기   (제자리 갱신)
```

- 기울기의 반대 방향으로 학습률만큼 파라미터를 수정
- 레이어와 모델이 **같은 배열을 공유**하므로 반드시 **`-=`(제자리 갱신)** 로 수정해야 학습이 반영됨 *(새 배열 대입 시 예전 가중치를 그대로 참조)*
- 학습 완료 후에는 출력된 **10개 점수 중 가장 큰 값**을 골라 숫자를 예측

---

<details>
<summary>참고: 기존 과제 안내 (환경 설정 및 구현 범위)</summary>

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py
pytest tests/ -v
```

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | `src/layers.py`, `src/activations.py`, `src/losses.py` | `Affine`, `ReLU`, `SoftmaxWithLoss` forward |
| 2 | `src/losses.py`, `src/activations.py`, `src/layers.py` | `SoftmaxWithLoss`, `ReLU`, `Affine` backward |
| 3 | `src/optimizers.py`, `src/training.py` | `SGD.update`, `train()` 4단계 연결 |

</details>
