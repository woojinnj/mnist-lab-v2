# NumPy 2층 신경망으로 구현한 손글씨 숫자 인식 (MNIST)

딥러닝 프레임워크 없이 **NumPy**만으로 2층 신경망의 핵심 학습 루프(`Forward -> Loss -> Backward -> Update`)를 직접 구현한 프로젝트입니다.

---

## Part 1. 전체 학습 흐름

### 1. 신경망 구조와 데이터(Shape) 흐름

미니배치 크기 `B = 128`, 은닉층 크기 `H = 128` 기준의 순전파·역전파 흐름입니다.

```text
[Forward]
x_batch (128, 784)
  ──▶ Affine 1 (W1, b1) ──▶ (128, 128)
  ──▶ ReLU              ──▶ (128, 128)
  ──▶ Affine 2 (W2, b2) ──▶ logits (128, 10)
  ──▶ SoftmaxWithLoss   ──▶ loss (scalar)

[Backward]
loss
  ──▶ SoftmaxWithLoss   ──▶ dlogits (128, 10)
  ──▶ Affine 2          ──▶ dW2 (128, 10), db2 (10,)  / dx (128, 128)
  ──▶ ReLU              ──▶ dx (128, 128)
  ──▶ Affine 1          ──▶ dW1 (784, 128), db1 (128,) / dx (128, 784)
  ──▶ SGD Update        ──▶ W1, b1, W2, b2 동시 갱신
```

### 2. 학습 파라미터 구성 (총 `101,770`개)

모델이 학습하는 대상은 `Affine 1`, `Affine 2`의 가중치와 편향 **4개 배열**이며, 역전파에서 구하는 `dW1, db1, dW2, db2`도 이와 1:1로 같은 shape을 갖습니다.

| 층 | 파라미터 | Shape | 원소 개수 | 역할 |
| :--- | :---: | :---: | ---: | :--- |
| **은닉층 (`Affine 1`)** | `W1` / `b1` | `(784, 128)` / `(128,)` | `100,352` / `128` | 784개 픽셀에서 128개 특징 추출 |
| **출력층 (`Affine 2`)** | `W2` / `b2` | `(128, 10)` / `(10,)` | `1,280` / `10` | 128개 특징을 0~9 숫자 점수(`logits`)로 변환 |
| **합계** | **4개 배열** | — | **`101,770`개** | 미니배치마다 기울기 계산 후 동시 수정 |

### 3. 미니배치 1스텝의 4단계 (`src/training.py`)

```python
logits = model.forward(x_batch, train=True)   # 1. Forward  : 예측 점수(logits) 계산 + 중간값(x, mask) 저장
loss   = criterion.forward(logits, y_batch)   # 2. Loss     : 확률 변환(Softmax) 및 오차(Cross Entropy) 계산
model.backward(criterion.backward())          # 3. Backward : 오차(dout) 역전파로 dW1, db1, dW2, db2 계산
optimizer.update(model.params, model.grads)   # 4. Update   : 4개 파라미터를 기울기 반대 방향으로 동시 갱신
```

| 모듈 | Forward (순전파) | Backward (역전파) | 핵심 포인트 |
| :--- | :--- | :--- | :--- |
| **`Affine`** (`src/layers.py`) | `x @ W + b` (`self.x` 저장) | `dW = x.T @ dout`, `db = sum(dout, axis=0)`, `dx = dout @ W.T` | `dout`은 앞 층의 `dW, db`를 구하기 위한 오차 전달 바통 |
| **`ReLU`** (`src/activations.py`) | `x <= 0` 위치를 `mask`에 저장 후 `0` 처리 | 저장한 `mask` 위치의 gradient를 `0`으로 차단 | 비선형성 부여 + gradient 통과 스위치 역할 |
| **`SoftmaxWithLoss`** (`src/losses.py`) | `logits -> 확률(y_prob) -> loss` | `(y_prob - y_true_onehot) / batch_size` | 역전파의 출발점 (`dlogits` 생성) |
| **`SGD`** (`src/optimizers.py`) | — | `params[key] -= self.lr * grads[key]` | 레이어와 배열 객체를 공유하므로 **제자리(`-=`) 갱신** 필수 |

---

## Part 2. 핵심 개념 심화: `Softmax + Cross Entropy` 결합 미분

### 1. 왜 두 층을 하나로 묶어서 미분하는가?

- **따로 미분할 때**: Softmax 출력 $p_i = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$는 분모 때문에 모든 입력 $z_k$와 얽혀 있어, 샘플마다 복잡한 $10 \times 10$ Jacobian 행렬을 계산해야 합니다.
- **묶어서 미분할 때**: 정답 클래스가 $t$인 샘플 하나의 손실을 로그 성질로 풀어 편미분하면 중간 항이 깔끔하게 소거됩니다.

$$L = -\ln p_t = -\ln \left(\frac{e^{z_t}}{\sum_j e^{z_j}}\right) = -z_t + \ln \left(\sum_j e^{z_j}\right)$$

$$\frac{\partial L}{\partial z_k} = -\mathbb{1}[k = t] + \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k - y_k$$

미니배치 평균 $L_{\text{batch}} = \dfrac{1}{B}\sum_{n=1}^{B} L^{(n)}$까지 반영한 최종 역전파 식은 단 한 줄입니다:

$$\text{dx} = \frac{\partial L_{\text{batch}}}{\partial z} = \frac{\text{예측 확률}(p) - \text{정답 one-hot}(y)}{B}$$

### 2. Gradient `(p - y) / B`의 직관 (3클래스 예시)

정답이 **클래스 1** (`y = [0, 1, 0]`)일 때, 모델의 예측 확률이 `p = [0.2, 0.7, 0.1]`이라면:

| 클래스 | 예측 확률 `p` | 정답 `y` | `p - y` (Gradient 방향) | SGD 업데이트 (`z -= lr * grad`) 효과 |
| :---: | :---: | :---: | :---: | :--- |
| **0 (오답)** | `0.2` | `0` | **`+0.2`** (양수) | 점수(logit)를 **줄임** (더 틀린 오답을 더 강하게 감소) |
| **1 (정답)** | `0.7` | `1` | **`-0.3`** (음수) | 점수(logit)를 **키움** (확률 `0.7 -> 1.0` 방향) |
| **2 (오답)** | `0.1` | `0` | **`+0.1`** (양수) | 점수(logit)를 **줄임** |

- **한 샘플의 gradient 합은 항상 `0`** (`+0.2 - 0.3 + 0.1 = 0`): $\sum p_k = 1$, $\sum y_k = 1$이기 때문입니다.
- **배치 크기 `B`로 나누는 이유**: Forward에서 배치 평균(`np.mean`)을 구했으므로 Backward에서도 같은 스케일로 맞춰야 합니다.

### 3. 실전 구현과 수치 안정성 (`src/losses.py`)

```python
# Forward
shifted = logits - np.max(logits, axis=1, keepdims=True)         # ① Max-Shift (overflow 방지)
exp_z = np.exp(shifted)
self.y_prob = exp_z / np.sum(exp_z, axis=1, keepdims=True)
self.y_true = y_true

batch_size = logits.shape[0]
correct_probs = self.y_prob[np.arange(batch_size), y_true]
loss = -np.mean(np.log(np.clip(correct_probs, 1e-7, 1.0)))       # ② clip으로 log(0) 방지

# Backward
dx = self.y_prob.copy()                                          # ③ 원본 보존 + one-hot 없이 제자리 연산
dx[np.arange(batch_size), self.y_true] -= 1
dx = dx / batch_size
```

1. **Max-Shift (`logits - max`)**: 큰 logit에서 `np.exp()`가 `inf`/`NaN`으로 터지는 것을 막습니다. 분자·분모에서 $e^{-\max}$가 약분되므로 Softmax 결과는 수학적으로 100% 동일합니다.
2. **`np.clip` vs `+ 1e-7`**: `log(p + 1e-7)`을 쓰면 정상 구간에서도 함수 자체를 변형시켜 미분 식($-\frac{1}{p}$)과 미세하게 어긋납니다. `np.clip`은 정상 구간 값을 그대로 유지해 수식과 정확히 일치합니다.
3. **One-hot 없는 깔끔한 Backward**: `(B, 10)` one-hot 행렬을 따로 만들지 않고 `y_prob` 복사본의 정답 인덱스 위치에서만 `1`을 빼 메모리와 연산을 줄입니다.

---

<details>
<summary>참고: 기존 과제 안내 (환경 설정 및 구현 범위)</summary>

### 빠른 시작

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

pytest tests/ -v
python tools/selfcheck.py --day 1
```

### 직접 구현 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | `src/layers.py` | `Affine.forward` |
| 1 | `src/activations.py` | `ReLU.forward` |
| 1 | `src/losses.py` | `SoftmaxWithLoss.forward` |
| 2 | `src/losses.py` | `SoftmaxWithLoss.backward` |
| 2 | `src/activations.py` | `ReLU.backward` |
| 2 | `src/layers.py` | `Affine.backward` |
| 3 | `src/optimizers.py` | `SGD.update` |
| 3 | `src/training.py` | `train()`의 Forward, Loss, Backward, Update 연결 |

</details>
