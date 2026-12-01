# NumPy 2층 신경망 손글씨 숫자 인식 (MNIST)

> 발표 순서: **발표에 앞서 → 1. 모델 구조와 학습 루프 → 2. Forward → 3. Loss → 4. Backward → 5. Update → 회고**

딥러닝 프레임워크 없이 **NumPy**만으로 2층 신경망의 순전파, 손실 계산, 역전파, 파라미터 갱신 전 과정을 직접 구현한 프로젝트입니다.

> **발표에 앞서 (지난 발표 정정)**
> 지난 발표에서는 **Gradient Check를 역전파 디버깅 도구로 활용하는 방법**을 전달하고자 했으나, 핵심 검증 과정을 충분히 확인·설명하지 않고 생략하면서 의도와 다르게 잘못 전달된 부분이 있었습니다.
> 이번 발표에서는 별도의 추가 실험을 진행하기보다, **구현한 코드의 전체 흐름(`Forward → Loss → Backward → Update`)과 기본 개념을 정확히 이해하고 설명하는 데** 초점을 맞춰 준비했습니다.

---

## 1. 모델 구조와 학습 루프

### 신경망 구조 (`src/network.py`)

```text
[Forward]
입력 이미지 (B, 784) ──▶ Affine 1 (W1, b1) ──▶ (B, 128) ──▶ ReLU ──▶ Affine 2 (W2, b2) ──▶ logits (B, 10) ──▶ SoftmaxWithLoss ──▶ loss (스칼라)

[Backward]
loss ──▶ SoftmaxWithLoss (dx) ──▶ Affine 2 (dW2, db2, dx) ──▶ ReLU (mask 차단) ──▶ Affine 1 (dW1, db1) ──▶ SGD (in-place update)
```

- **학습 대상 파라미터 (총 4개, 101,770개 원소)**
  - **은닉층 (`Affine 1`)**: `W1 (784×128)`, `b1 (128)`
  - **출력층 (`Affine 2`)**: `W2 (128×10)`, `b2 (10)`

### 학습 1스텝의 4단계 (`src/training.py`)

```python
logits = model.forward(x_batch, train=True)   # 1. Forward  : 입력을 각 층에 통과시켜 logits 계산
loss   = criterion.forward(logits, y_batch)   # 2. Loss     : 확률 변환 후 정답과의 Cross Entropy 손실 계산
model.backward(criterion.backward())          # 3. Backward : 연쇄법칙으로 각 파라미터의 기울기(grads) 계산
optimizer.update(model.params, model.grads)   # 4. Update   : 기울기 반대 방향으로 파라미터 제자리 갱신
```

---

## 2. Forward — 순전파 (`src/layers.py`, `src/activations.py`)

입력 배치 `x (B, 784)`가 각 층을 순서대로 통과하며 클래스별 원시 점수(`logits`)를 계산합니다.

| 계층 | 계산 | 역전파를 위해 저장하는 값 |
| :--- | :--- | :--- |
| **Affine** | `x @ self.W + self.b` (선형 변환, `b`는 브로드캐스팅) | 입력 `self.x` (`dW` 계산에 필요) |
| **ReLU** | `x <= 0`인 위치를 `0`으로 마스킹 (비선형성 부여) | 불리언 배열 `self.mask = (x <= 0)` |

- `ReLU`의 비선형성이 없으면 `Affine`을 여러 층 쌓아도 하나의 선형 변환과 같아집니다.
- `ReLU.forward`는 원본 입력 배열을 훼손하지 않도록 `x.copy()` 후 마스킹합니다.
- 모델의 최종 출력은 확률이 아닌 원시 점수 **`logits (B, 10)`**입니다.

---

## 3. Loss — 손실 계산 (`src/losses.py`)

`SoftmaxWithLoss.forward(logits, y_true)`는 점수를 확률로 바꾸고 정답과의 오차를 하나의 스칼라 손실로 계산합니다.

```python
shifted = logits - np.max(logits, axis=1, keepdims=True)       # ① 최댓값 빼기 (exp 오버플로우 방지)
exp_z = np.exp(shifted)
self.y_prob = exp_z / np.sum(exp_z, axis=1, keepdims=True)     # ② 각 행의 합이 1인 확률 분포로 변환
self.y_true = y_true                                           # ③ 역전파를 위해 확률과 정답 저장

correct_probs = self.y_prob[np.arange(batch_size), y_true]
loss = -np.mean(np.log(np.clip(correct_probs, 1e-7, 1.0)))     # ④ 정답 확률에 -log 후 배치 평균
```

- 각 행에서 최댓값을 빼더라도 Softmax 확률 결과는 수학적으로 동일합니다.
- `np.clip`으로 `log(0)` 오류를 방지하면서 원래 손실 수식을 그대로 유지합니다.

---

## 4. Backward — 역전파 (`src/losses.py`, `src/layers.py`, `src/activations.py`)

순전파의 역순(`SoftmaxWithLoss → Affine 2 → ReLU → Affine 1`)으로 연쇄법칙을 적용해 각 파라미터의 기울기(`dW`, `db`)를 구합니다.

| 계층 | 역전파 수식 / 동작 | 핵심 포인트 |
| :--- | :--- | :--- |
| **SoftmaxWithLoss** | `dx = (y_prob - y_true) / batch_size` | 정답 위치만 `1`을 빼고, 순전파에서 배치 평균을 냈으므로 `batch_size`로 나눔 |
| **Affine** | `dW = x.T @ dout`<br>`db = np.sum(dout, axis=0)`<br>`dx = dout @ W.T` | 편향 `b`는 배치의 모든 샘플에 더해졌으므로 배치 방향(`axis=0`)으로 합산 |
| **ReLU** | `dx = dout.copy(); dx[self.mask] = 0` | 순전파에서 `x <= 0`이었던 위치는 기울기도 `0`으로 차단 |

- `TwoLayerNet.backward()`는 모든 레이어를 역순으로 호출한 뒤 `dW1, db1, dW2, db2`를 `model.grads` 딕셔너리에 모읍니다.

---

## 5. Update — 파라미터 갱신 (`src/optimizers.py`)

`SGD.update(params, grads)`는 계산된 기울기의 반대 방향으로 학습률(`lr`)만큼 파라미터를 이동시킵니다.

```python
for key in params:
    params[key] -= self.lr * grads[key]   # 반드시 제자리(in-place) 갱신
```

- **제자리(`-=`) 갱신이 필수인 이유**: `Affine` 레이어의 `self.W`, `self.b`와 `model.params`는 **같은 NumPy 배열 객체**를 공유합니다.
- `params[key] = params[key] - ...`처럼 새 배열을 만들어 재할당하면 레이어는 갱신 전 배열을 계속 참조해 학습이 진행되지 않습니다.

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
