# DisCo → TSP 改寫說明

這份改寫把原本的 **graph generation** 訓練主程式，改成比較接近 **TSP edge-selection / conditional denoising** 的版本。

## 檔案

- `train_tsp.py`
- `loader/load_tsp_data.py`
- `decode_tsp.py`
- `eval_tsp.py`

## 核心改動

1. **node 不再做 diffusion**
   - TSP 的節點座標是條件，不是要重建的類別。
   - `diffuser.diffuse_node = False`

2. **edge label 改成二元分類**
   - `0 = edge 不在最終 tour`
   - `1 = edge 在最終 tour`

3. **資料格式改成 TSP**
   - `x`: 城市座標 `[N, 2]`
   - `dist`: 距離矩陣 `[N, N]`
   - `tour`: ground-truth tour
   - `edge_attr[..., 1:]`: one-hot edge label

4. **訓練 loss 改成 TSP 任務**
   - edge reconstruction CE loss
   - degree penalty，鼓勵每個節點的預測 degree 接近 2

5. **評估改成 CO 指標**
   - feasible rate
   - gap percent

6. **解碼**
   - `greedy_decode_tour`
   - 選配 `2-opt` 改善

## 使用方式

### 1. 隨機 Euclidean TSP（先跑通流程）

```bash
python train_tsp.py --dataset random_euclidean --graph_size 20 --epochs 50 --device 0
```

### 2. TSPLIB

先安裝：

```bash
pip install tsplib95
```

將 `.tsp` 與對應 `.opt.tour` 放在：

```text
data/tsplib/
  berlin52.tsp
  berlin52.opt.tour
  eil51.tsp
  eil51.opt.tour
```

再跑：

```bash
python train_tsp.py --dataset tsplib --tsplib_root data/tsplib --device 0
```

## 注意

- 這版是**把原本 DisCo 訓練骨架改成 TSP 版本**，不是完整 reproduction。
- `TauLeaping` 雖然保留匯入，但目前訓練與評估主要走的是 noisy edge reconstruction + greedy decoding。
- 若你要做真正強的 TSP solver，下一步應該再加：
  - subtour penalty / connectivity constraint
  - better decoder（beam / matching / ILP repair）
  - 以 Concorde/LKH 產生大量最優或高品質 supervised labels

## 推薦資料來源

### A. TSPLIB
適合 **benchmark / evaluation / 小型 supervised 實驗**。

### B. Random Euclidean TSP（訓練時隨機生成）
適合 **大量訓練資料**；很多 learned TSP 方法都會用這種做法。
