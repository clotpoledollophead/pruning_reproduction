# 評估時使用的 prompt

本文件記錄剪枝重現實驗中，zero-shot 評估實際餵給模型的 prompt。
內容由 lm-eval 實際渲染產生（2026-12-15）。

## 1. 每個模型都用一樣的 prompt 嗎？

**是的。** Qwen3-4B/8B/14B-Base 的所有方法和 dense baseline，都用同一套統一評估（`unified_eval/unified_eval.py`）。設定如下：

- **工具與任務：** lm-eval 0.4.9 內建任務模板。SIQA 是唯一例外，用 `unified_eval/tasks/social_iqa_pq.yaml`，它和官方 `social_iqa` 模板相同，只換了資料來源，以避開 `trust_remote_code`。
- **評估方式：** 0-shot，不使用 chat template，也沒有系統提示。
- **評分方式：** 不讓模型生成答案。對每個候選答案，計算「prompt + 分隔符 + 候選答案」中候選答案部分的 log-likelihood，選最高者。分隔符是一個空格。
- **指標：** 有 `acc_norm` 的任務用 `acc_norm`（依候選答案長度正規化），否則用 `acc`。
- **模型之間的差別：** 只有 tokenizer。Qwen3 三個尺寸共用同一個 tokenizer，所以 token 序列也完全相同。
- **版本比對：** 已比對 lm-eval 0.4.1、0.4.2（GISP repo 自帶）和 0.4.9 這 8 個任務的模板與前處理程式，三者完全相同。

各模型、各評估的差異列在第 3 節。

## 2. 各任務的 prompt

符號說明：

- `{{x}}` 代表資料集欄位。
- `⟨候選⟩` 代表被評分、接在 prompt 後面的部分。
- 範例取自各評估 split 的第一筆資料。

### BoolQ

- **資料：** `super_glue/boolq` validation，3,270 筆
- **指標：** acc

模板：

```
{{passage}}
Question: {{question}}?
Answer: ⟨no | yes⟩
```

範例（passage 已截短）：

```
Ethanol fuel -- All biomass goes through at least some of these steps: ... producing ethanol from corn uses much less petroleum than producing gasoline.
Question: does ethanol take more energy make that produces?
Answer: ⟨no⟩ ✓ / ⟨yes⟩
```

### PIQA

- **資料：** `piqa` validation，1,838 筆
- **指標：** acc_norm

模板：

```
Question: {{goal}}
Answer: ⟨{{sol1}} | {{sol2}}⟩
```

範例：

```
Question: How do I ready a guinea pig cage for it's new occupants?
Answer: ⟨Provide the guinea pig with a cage full of a few inches of bedding made of ripped paper strips, you will also need to supply it with a water bottle and a food dish.⟩ ✓
      / ⟨Provide the guinea pig with a cage full of a few inches of bedding made of ripped jeans material, you will also need to supply it with a water bottle and a food dish.⟩
```

### HellaSwag

- **資料：** `hellaswag` validation，10,042 筆
- **指標：** acc_norm

模板：

```
{{activity_label}}: {{ctx_a}} {{ctx_b 首字大寫}} ⟨4 個續寫之一⟩
```

前處理：去掉 WikiHow 的 ` [title]` 等方括號標記，並合併重複空格。

範例：

```
Roof shingle removal: A man is sitting on a roof. He ⟨is using wrap to wrap a pair of skis.⟩
                                                      / ⟨is ripping level tiles off.⟩
                                                      / ⟨is holding a rubik's cube.⟩
                                                      / ⟨starts pulling up roofing on a roof.⟩ ✓
```

### WinoGrande

- **資料：** `winogrande`（winogrande_xl）validation，1,267 筆
- **指標：** acc

WinoGrande 的格式和其他任務相反：變動的是前文，後半句固定。句子在 `_` 處切開，`_` 分別換成兩個選項形成兩種前文，比較哪種前文讓同一段後半句的機率較高。

範例：

```
前文 A: Sarah was a much better surgeon than Maria so Sarah    ✓
前文 B: Sarah was a much better surgeon than Maria so Maria
被評分的後半句: ⟨always got the easier cases.⟩
```

### ARC-Easy / ARC-Challenge

- **資料：** `allenai/ai2_arc` test。ARC-Easy 2,376 筆，ARC-Challenge 1,172 筆
- **指標：** acc_norm

模板：

```
Question: {{question}}
Answer: ⟨{{choices.text[i]}}⟩
```

ARC-Easy 範例：

```
Question: Which statement best explains why photosynthesis is the foundation of most food webs?
Answer: ⟨Sunlight is the source of energy for nearly all ecosystems.⟩ ✓
      / ⟨Most ecosystems are found on land instead of in water.⟩
      / ⟨Carbon dioxide is more available than other gases.⟩
      / ⟨The producers in all ecosystems are plants.⟩
```

ARC-Challenge 範例：

```
Question: An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation?
Answer: ⟨Planetary density will decrease.⟩ / ⟨Planetary years will become longer.⟩
      / ⟨Planetary days will become shorter.⟩ ✓ / ⟨Planetary gravity will become stronger.⟩
```

注意：用的是 `arc_challenge`，不是 `arc_challenge_chat`。後者是 A/B/C/D 選擇題格式，我們沒有使用。

### OpenBookQA

- **資料：** `openbookqa`（main）test，500 筆
- **指標：** acc_norm

OpenBookQA 的模板只有題幹，沒有 `Question:` / `Answer:` 前綴，也不提供 open book 的事實句：

```
{{question_stem}} ⟨{{choices.text[i]}}⟩
```

範例：

```
A person wants to start saving money so that they can afford a nice vacation at the end of the year. After looking over their budget and expenses, they decide the best way to save money is to
  ⟨make more phone calls⟩ / ⟨quit eating lunch out⟩ ✓ / ⟨buy less with monopoly money⟩ / ⟨have lunch with friends⟩
```

### SIQA

- **資料：** `allenai/social_i_qa` validation（parquet 版），1,954 筆
- **指標：** acc

模板：

```
Q: {{context}} {{question}}
A: ⟨{{answerA}} | {{answerB}} | {{answerC}}⟩
```

範例：

```
Q: Tracy didn't go home that evening and resisted Riley's attacks. What does Tracy need to do before this?
A: ⟨make a new plan⟩ / ⟨Go home and see Riley⟩ / ⟨Find somewhere to go⟩ ✓
```

## 3. 各模型與各次評估的差異

| 評估 | 模型 | 工具 | 任務 | Prompt |
|---|---|---|---|---|
| 主實驗：Dense、GISP、SliceGPT、Lang-Prune、Minitron，以及之後加入的 Wanda、SparseGPT、LLM-Pruner | Qwen3-4B/8B/14B-Base | 統一評估，lm-eval 0.4.9 | 上述 8 個任務 | 第 2 節，全部相同 |
| 原始模型：GISP | Llama-3-8B | GISP 自己的評估（環境中的 lm-eval 0.4.9）＋ PPL | 7 個任務（沒有 SIQA） | 與第 2 節相同；tokenizer 是 Llama-3 的 |
| 原始模型：SliceGPT | Phi-2 | SliceGPT 的 `run_lm_eval.py`，lm-eval 0.4.1 | PIQA、HellaSwag、ARC-e、ARC-c、WinoGrande | 與第 2 節相同。SliceGPT 腳本對 PIQA、HellaSwag、ARC 取 acc_norm，對 WinoGrande 取 acc |
| 原始模型：SliceGPT | OPT-6.7B | `run_slicegpt.py` | 只算 WikiText-2 PPL | 沒有 prompt，用原始文字 |
| 原始模型：Lang-Prune | Qwen3-8B | Lang-Prune 自己的評估 | 只算 25 種語言的 mC4 PPL | 沒有 prompt，用原始文字 |
| 原始模型：Minitron | Llama-3.1-8B → 4.5B | 統一評估 | 8 個任務 | 與第 2 節相同；tokenizer 是 Llama-3.1 的 |
| ~~ARMOR 原始模型~~ | ~~Qwen2.5-7B~~ | 已取消 | ~~few-shot 的 MMLU、GSM8K 等~~ | — |

## 4. 效率量測的輸入

效率量測不用文字 prompt。輸入是固定亂數種子產生的隨機 token id：

- **Prefill：** 512 個 token。
- **生成：** 取前 128 個 token 當 prompt，greedy 生成 128 個 token。

所有模型的輸入 token 序列都相同。

## 5. 第二套評估：選項字母格式（`results_mc/`，2026-12-16 起）

這一套依照 `prompt-samples/` 的格式，所有 Qwen3 實驗都用它重跑一次，結果另存在 `results_mc/`。上面第 1–4 節的 lm-eval 結果（`results/`）保留不動。

- **prompt 來源：** 直接呼叫 `prompt-samples/task_data.py` 的 `format_example(row, task)`，沒有改寫。
- **格式：** 先放題目，每個選項各一行 `X: 選項`，最後一行是 `Answer:`。BoolQ 不列選項，直接以 `Answer:` 結尾。
- **驗證：** 8 個任務的第一題，渲染結果都和 `prompt-samples/<task>/first_input.txt` 逐字相同。
- **資料：** 存成 `unified_eval/mc_data/*.jsonl`，由 `unified_eval/build_mc_data.py` 產生。每個方法的環境讀到的資料完全一樣。split 和第一套相同：ARC 與 OpenBookQA 用 test，其他用 validation。
- **評分方式：** 不讓模型生成答案。比較每個選項標籤的 log P(" X" | prompt)，選最高者，指標是 acc。
  - 一般任務的標籤是 A/B/C/D…；ARC 的標籤照每題自己的（少數題目是 1–4 或 A–E）；BoolQ 的標籤是 yes/no。
  - Qwen 會把 " 1" 切成兩個 token（空白 + 1）。同一題所有標籤共用前面的空白 token，所以把它接到 prompt 後面，再比下一個 token，排名不受影響。
- **數值設定：** 每題單獨跑（batch 1，不 padding），lm_head 用 fp32 計算。
  - 原因：bf16 的 logit 常常讓兩個選項完全同分，一旦 batch 形狀改變，答案就會翻。實測 64 題 PIQA 裡有 4 題因此翻轉。
  - fp32 下，batch 跑法和逐題跑法的結果完全一致，可見 padding 的寫法本身正確。
- **重跑範圍：**
  - 重新剪枝（沒有存模型，或存的格式不方便重新載入）：GISP、SliceGPT、Wanda、SparseGPT。
  - 只重新評估（存了完整剪枝模型，而剪枝本身不會用到評估 prompt）：Dense、Lang-Prune、LLM-Pruner、Minitron。
  - 不包含：原始模型的驗證工作（`4x_orig_*`），因為那些照各論文自己的評估流程跑。
