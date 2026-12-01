# NumPy 2층 신경망 손글씨 숫자 인식 (MNIST)

> 발표 순서: **발표에 앞서 → 1. 모델 구조와 학습 루프 → 2. Forward → 3. Loss → 4. Backward → 5. Update → 회고**

> **발표에 앞서**
> 원래 이번 두 번째 발표는 추가 구현이나 실험 위주로 진행해야 하지만, 지난 발표를 돌아보며 기본 이해가 부족하다고 느꼈습니다.
> 개념을 다시 복습하고자 **2층 신경망의 기본 흐름(`Forward → Loss → Backward → Update`)** 중심으로 준비한 점 먼저 양해 부탁드립니다.

---

## 1. 모델 구조와 학습 루프

```text
[Forward]  입력 (B, 784) ──▶ Affine 1 ──▶ ReLU ──▶ Affine 2 ──▶ logits (B, 10) ──▶ SoftmaxWithLoss ──▶ loss
[Backward] loss ──▶ SoftmaxWithLoss ──▶ Affine 2 ──▶ ReLU ──▶ Affine 1 ──▶ SGD (update)
```

- **학습 파라미터 (4개)**: `W1 (784×128)`, `b1 (128)`, `W2 (128×10)`, `b2 (10)`

```python
logits = model.forward(x_batch, train=True)   # 1. Forward  : logits 계산
loss   = criterion.forward(logits, y_batch)   # 2. Loss     : Cross Entropy 손실 계산
model.backward(criterion.backward())          # 3. Backward : 기울기(grads) 계산
optimizer.update(model.params, model.grads)   # 4. Update   : 파라미터 갱신
```

---

## 2. Forward — 순전파

| 계층 | 연산 | 역전파용 저장 값 |
| :--- | :--- | :--- |
| **Affine** | `x @ W + b` (선형 변환) | 입력 `self.x` |
| **ReLU** | `x <= 0`을 `0`으로 차단 (비선형성) | `self.mask = (x <= 0)` |

- 최종 출력은 확률이 아닌 숫자별 원시 점수 **`logits (B, 10)`**

---

## 3. Loss — 손실 계산

```python
self.y_prob = softmax(logits)                                  # ① 점수를 확률로 변환
self.y_true = y_true                                           # ② 역전파용 확률·정답 저장
correct_probs = self.y_prob[np.arange(batch_size), y_true]
loss = -np.mean(np.log(np.clip(correct_probs, 1e-7, 1.0)))     # ③ 정답 확률에 -log 후 배치 평균
```

- 정답 확률이 `1`에 가까울수록 손실은 `0`에 가까워지고, 낮을수록 커짐

---

## 4. Backward — 역전파

| 계층 | 역전파 연산 | 설명 |
| :--- | :--- | :--- |
| **SoftmaxWithLoss** | `dx = (y_prob - y_true) / batch_size` | 정답 자리만 `1`을 빼고 배치 크기로 나눔 |
| **Affine** | `dW = x.T @ dout`, `db = sum(dout, axis=0)`, `dx = dout @ W.T` | 가중치·편향 기울기 계산 후 앞 층으로 `dx` 전달 |
| **ReLU** | `dx[self.mask] = 0` | 순전파에서 `0` 이하였던 위치의 기울기 차단 |

---

## 5. Update — 파라미터 갱신

```python
for key in params:
    params[key] -= self.lr * grads[key]   # 제자리(in-place) 갱신
```

- 레이어와 `model.params`가 **같은 배열을 공유**하므로 반드시 **`-=`** 로 제자리 갱신해야 학습이 반영됨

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
