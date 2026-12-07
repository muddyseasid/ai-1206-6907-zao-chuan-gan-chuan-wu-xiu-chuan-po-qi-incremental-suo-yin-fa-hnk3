# drydock_bay_index 技术规格与数据契约

## 1. 模块依赖与单向 DAG 约定
- 基础层（零兄弟模块依赖）：`dock_delta_ingestor`、`typhoon_delay_revoker`、`drydock_audit_store`、`dock_eval_harness`。
- 索引层：`keel_block_inv_idx` 仅依赖 `dock_delta_ingestor.contracts`。
- 召回层：`berth_slot_retriever` 依赖 `keel_block_inv_idx` 与 `typhoon_delay_revoker` 的公开契约/服务门面。
- 精排层：`dock_yield_ranker` 依赖 `berth_slot_retriever.contracts`。
- 控制层：`dock_gen_controller` 协调 `keel_block_inv_idx`、`berth_slot_retriever` 与 `drydock_audit_store` 的公开服务门面与 `sqlite_store`。

## 2. 数值与时间区间数学规格
1. **半开修期窗口 `[start_ts, end_ts)`**：
   - 合法修期窗口满足 `start_ts < end_ts`（整型 Unix Epoch 秒或逻辑小时槽）。
   - 区间重叠判断：`overlap(A, B) <=> max(A.start, B.start) < min(A.end, B.end)`。
   - 时间点归属：`t in [start, end) <=> start <= t < end`。
2. **多路 RRF 秩融合与 IPS 纠偏**：
   - 对于候选泊位 `d`，设其在第 `r` 路中的 1-based 名次为 `rank_r(d)`：
     `RRF(d) = sum_r (w_r / (k_rrf + rank_r(d)))`，默认 `k_rrf = 60.0`。
   - IPS 逆倾向纠偏权重：`w_ips(pos) = 1.0 / max(propensity(pos), eps_prop)`，与 RRF 秩分相乘后按固定次序归约。
3. **平移 LogSumExp 与 Softmax（FP64）**：
   - 给定实数向量 `z = [z_1, ..., z_m]`：
     `m* = max_i z_i`
     `LogSumExp(z) = m* + log(sum_i exp(z_i - m*))`
     `Softmax(z)_i = exp(z_i - m*) / sum_j exp(z_j - m*)`
   - 相对高精度 `Decimal` 参考实现的绝对误差上界：`atol <= 1e-9`。
4. **批不变性精排得分**：
   - 每艘待进坞船舶 `v` 拥有长度 `L_v <= L_max` 的有效特征序列，在拼批时通过 `valid_mask[b, t] in {0, 1}` 屏蔽补齐位置。
   - 所有均值、方差与加权归约仅在 `valid_mask == 1` 的元素上逐样本计算，严禁跨样本求均值/方差。
   - 误差要求：`|score_single(v) - score_batch(batch)[v]| <= 1e-9`。
5. **离线评测指标与除零防护**：
   - `MRR = (1 / |Q_valid|) * sum_q (1 / first_rel_rank_q)`
   - `DCG@K = sum_{i=1}^{min(K, |ranked|)} (2^{rel_i} - 1) / log2(i + 1)`，`NDCG@K = DCG@K / IDCG@K`
   - `Recall@K = |ranked[:K] & relevant| / |relevant|`
   - 当 `ranked == []` 时记录 `EMPTY_POOL`；当 `relevant == set()` 时记录 `NO_RELEVANT`；对应单查询指标安全置 `0.0`，聚合时按有效查询计数分母保护。

## 3. 退化与异常原因码
| 原因码 | 触发模块 | 含义 |
|---|---|---|
| `INVALID_DRAFT_RANGE` | `dock_delta_ingestor` | 吃水深度非正或超出船坞物理极限 |
| `INVERTED_REPAIR_WINDOW` | `dock_delta_ingestor` | `end_ts <= start_ts` 或缺少起止时间戳 |
| `NON_FINITE_TONNAGE` | `dock_delta_ingestor` | 龙骨载荷或排水量含 `NaN` / `Inf` / 无法解析值 |
| `DUPLICATE_DELTA_EVENT` | `dock_delta_ingestor` | `(delta_id, event_seq)` 已处理过的幂等重复事件 |
| `TYPHOON_WINDOW_BLOCKED` | `typhoon_delay_revoker` | 泊期窗口命中台风滞港或坞门检修半开墓碑区间 |
| `STALE_GENERATION_VERSION` | `dock_gen_controller` | 提交的 `expected_version` 落后于 SQLite 当前版本 |
| `CONFIG_HASH_MISMATCH` | `dock_gen_controller` | 下游缓存指纹与当前生效配置指纹不一致 |
| `LEDGER_WRITE_DEGRADED` | `drydock_audit_store` | 目标账本路径不可写时的原子落盘失败降级 |
| `EMPTY_POOL` / `NO_RELEVANT` | `dock_eval_harness` | 离线评测中空候选集或零相关标注集安全标记 |

## 4. 发布前两版同单回放门禁规格
1. **隔离回放臂与同单原则**：
   - 在用版（incumbent）与待发版（candidate）必须以同一批原始增量、别名边、台风通知与同一份修船问单，在全新组件实例上确定性重建，回放过程不得读写在用活系统的索引/召回状态。
   - 每条问单分别在两臂上召回并精排，取精排后的有序泊位序列送入同一评测器计算 MRR/NDCG@K/Recall@K。
2. **问单计入口径**：
   - `has_signed_labels=false` 或正相关核签标注为空的问单判 `EXCLUDED_NO_LABELS`，不计入两版胜负，仅保留诊断。
   - 两臂均返回空榜的问单判 `EXCLUDED_BOTH_EMPTY`，不具可比排序信号，不计入胜负。
   - 旧版能返回核签泊位而新版空榜（`candidate.pool_size==0 且 incumbent.pool_size>0`）判 `EMPTY_POOL_REGRESSION`，该规则优先于指标比较，强制计退化。
3. **逐问胜负判定（仅对计入问单）**：按 `(MRR, NDCG@K, Recall@K)` 三元组字典序比较——待发严格更大为 `IMPROVED`，严格更小为 `REGRESSED`，完全相等为 `TIE`。
4. **批次区分与换版决策**：
   - 问单按 `batch_kind ∈ {regular, special}` 分桶统计改善/退化/空榜退化/平局。
   - 任一计入问单出现 `REGRESSED` 或 `EMPTY_POOL_REGRESSION` 即 `GATE_BLOCKED_REGRESSION`，决策 `KEEP_INCUMBENT`，不落地待发索引、不推进世代版本号。
   - 无退化且至少一问改善才 `GATE_OK` 并 `PROMOTE_CANDIDATE`；无退化也无改善时默认保留在用版。
   - 没有任何带核签问单存活时判 `GATE_BLOCKED_NO_LABELED_ORDERS`，拒绝在无可比证据下换版。
5. **回放指纹与新鲜度**：
   - 指纹对回放批次、两版世代号、`config_hash`、版本号、K 与全部问单（含核签标注、查询参数）做 SHA-256 摘要；任一绑定字段漂移即视为陈旧。
   - 待发索引落地（`config_hash` 旋转）后，落地前回放指纹立即失效，禁止据此换版，必须基于落地后状态重新回放，以新鲜结论生成发布回执。
6. **发布回执**：回执必须写明实际启用的世代 ID、版本号、`config_hash`、请求的待发世代、门禁决策、回放批次与新鲜指纹；阻断换版时实际启用版本保持为在用版，并追加 `REPLAY_GATE` 哈希链审计凭证。
