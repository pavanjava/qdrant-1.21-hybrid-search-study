# Qdrant 1.21 hybrid search: does reading less lose anything that matters?

Generated from the files in `results/`. Versions: qdrant_server 1.21.0, python 3.14.10, qdrant-client 1.21.0, sentence-transformers 6.3.0, transformers 5.27.1, torch 2.16.0, ir_datasets 0.6.3, numpy 2.5.5

## Findings
- Sanity: sparse on `text` queries gives nDCG@10 0.7231 against a published 0.719.
- E1 sparse cap 128: 2 documents left the top 10 (1 relevant, 0 not relevant, 1 unjudged); ΔnDCG@10 -0.0000 [-0.0005, +0.0005].
- E1 hybrid cap 128: 1 documents left the top 10 (0 relevant, 1 not relevant, 0 unjudged); ΔnDCG@10 -0.0001 [-0.0003, +0.0000].
- E1 sparse cap 64: 31 documents left the top 10 (13 relevant, 7 not relevant, 11 unjudged); ΔnDCG@10 +0.0093 [-0.0019, +0.0231].
- E1 hybrid cap 64: 14 documents left the top 10 (5 relevant, 2 not relevant, 7 unjudged); ΔnDCG@10 +0.0016 [-0.0070, +0.0121].
- E1 sparse cap 32: 108 documents left the top 10 (58 relevant, 15 not relevant, 35 unjudged); ΔnDCG@10 +0.0035 [-0.0191, +0.0275].
- E1 hybrid cap 32: 52 documents left the top 10 (30 relevant, 5 not relevant, 17 unjudged); ΔnDCG@10 +0.0006 [-0.0173, +0.0179].
- E1 sparse cap 16: 218 documents left the top 10 (131 relevant, 22 not relevant, 65 unjudged); ΔnDCG@10 -0.0448 [-0.0930, +0.0008].
- E1 hybrid cap 16: 116 documents left the top 10 (65 relevant, 11 not relevant, 40 unjudged); ΔnDCG@10 -0.0186 [-0.0463, +0.0083].
- E1 sparse cap 8: 327 documents left the top 10 (193 relevant, 39 not relevant, 95 unjudged); ΔnDCG@10 -0.1004 [-0.1656, -0.0404].
- E1 hybrid cap 8: 162 documents left the top 10 (94 relevant, 19 not relevant, 49 unjudged); ΔnDCG@10 -0.0260 [-0.0631, +0.0093].
- E2 oversampling 1: by_shard vs by_segment dense ΔnDCG@10 +0.0000 [+0.0000, +0.0000]; cold disk reads 182.7 MB → 77.8 MB (-57%).
- E2 oversampling 2: by_shard vs by_segment dense ΔnDCG@10 +0.0000 [+0.0000, +0.0000]; cold disk reads 272.3 MB → 105.9 MB (-61%).
- E2 oversampling 4: by_shard vs by_segment dense ΔnDCG@10 +0.0000 [+0.0000, +0.0000]; cold disk reads 450.4 MB → 149.4 MB (-67%).
- E3: causes of lost relevant documents in hybrid, summed over all settings: sparse 177, dense 0, fusion 10, truncation 7.

## Ingestion, disk and memory

171332 points in 8 segments. Corpus tokens {'min': 2, 'median': 242.0, 'max': 36458}, 9362 documents over the sparse model's token limit, 42140 with empty abstracts. Dense tokens {'min': 9, 'median': 232.0, 'max': 32943}; 21 long documents were encoded on the CPU and 5 exceed the dense model's stated context. Non-zero dimensions per document {'min': 6, 'median': 206.0, 'max': 971}, per narrative query {'min': 36, 'median': 85.5, 'max': 252}.

| step | seconds |
|---|---|
| dataset_load | 1.9 |
| dense_model_load | 11.4 |
| sparse_model_load | 1.4 |
| dense_encode | 10499.7 |
| sparse_encode | 2045.1 |
| upload | 97.3 |
| indexing_wait | 34.5 |
| total | 12691.2 |

| throughput | per second |
|---|---|
| dense_encode_docs | 16.3 |
| sparse_encode_docs | 83.8 |
| upload_points | 1761.6 |

| query encoding | mean ms |
|---|---|
| dense_text | 23.9 |
| dense_narrative | 25.5 |
| sparse_text | 10.2 |
| sparse_narrative | 11.4 |

| on disk | MB |
|---|---|
| dataset | 166.8 |
| dense_model | 1521.1 |
| sparse_model | 63.3 |
| dense_vector_cache | 526.4 |
| sparse_vector_cache | 272.4 |
| collection_allocated | 1040.9 |
| collection_apparent | 1553.2 |

| collection component | MB allocated |
|---|---|
| dense_originals | 526.41 |
| dense_quantized | 34.45 |
| id_tracker.deleted | 0.03 |
| id_tracker.mappings | 2.23 |
| id_tracker.versions | 1.38 |
| metadata | 0.03 |
| mutable_id_tracker.mappings | 0.02 |
| mutable_id_tracker.versions | 0.01 |
| payload_index | 0.03 |
| payload_storage | 40.55 |
| segment.json | 0.03 |
| vector_index-dense | 5.15 |
| vector_index-sparse | 188.89 |
| vector_storage-sparse | 201.72 |
| version.info | 0.03 |
| wal | 39.92 |

Collection bytes per document: 6075. Peak process RAM 7.62 GB; container RAM (all collections) 4.16 GB.

## Baseline (uncut, by_segment)

| run | nDCG@10 | nDCG@100 | MRR@10 | MAP@100 | P@10 | R@10 | R@100 | Hit@1 | Hit@10 | Judged@10 | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse | 0.6142 | 0.4811 | 0.7742 | 0.0902 | 0.6520 | 0.0163 | 0.1196 | 0.6600 | 0.9600 | 0.7480 | 4.2 | 5.8 | 8.6 |
| dense | 0.7116 | 0.5177 | 0.8873 | 0.0965 | 0.7520 | 0.0187 | 0.1234 | 0.8400 | 0.9600 | 0.8040 | 4.6 | 5.7 | 6.8 |
| exact_dense | 0.7138 | 0.5191 | 0.9073 | 0.0968 | 0.7540 | 0.0188 | 0.1238 | 0.8600 | 0.9800 | 0.8060 | 36.2 | 40.2 | 46.9 |
| hybrid | 0.6915 | 0.5249 | 0.8640 | 0.1014 | 0.7280 | 0.0182 | 0.1293 | 0.8000 | 0.9600 | 0.7940 | 5.8 | 7.0 | 8.1 |
| sparse_text | 0.7231 | 0.5957 | 0.9289 | 0.1203 | 0.7900 | 0.0201 | 0.1537 | 0.8800 | 1.0000 | 0.9060 | 3.9 | 4.8 | 5.5 |

## E1: max_sparse_dims

Longest narrative query: 252 terms. Queries actually cut: cap 128: 8, cap 64: 36, cap 32: 50, cap 16: 50, cap 8: 50.

![e1_quality](e1_quality.png)

![e1_lost](e1_lost.png)

| run | nDCG@10 | nDCG@100 | MRR@10 | MAP@100 | P@10 | R@10 | R@100 | Hit@1 | Hit@10 | Judged@10 | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse_uncut | 0.6142 | 0.4811 | 0.7742 | 0.0902 | 0.6520 | 0.0163 | 0.1196 | 0.6600 | 0.9600 | 0.7480 | 4.1 | 6.7 | 11.1 |
| hybrid_uncut | 0.6915 | 0.5247 | 0.8640 | 0.1014 | 0.7280 | 0.0182 | 0.1293 | 0.8000 | 0.9600 | 0.7940 | 5.9 | 7.4 | 8.9 |
| sparse_128 | 0.6142 | 0.4804 | 0.7737 | 0.0902 | 0.6520 | 0.0163 | 0.1195 | 0.6600 | 0.9600 | 0.7480 | 4.2 | 5.4 | 7.0 |
| hybrid_128 | 0.6914 | 0.5246 | 0.8640 | 0.1013 | 0.7280 | 0.0182 | 0.1292 | 0.8000 | 0.9600 | 0.7920 | 5.8 | 7.3 | 8.8 |
| sparse_64 | 0.6235 | 0.4821 | 0.7679 | 0.0905 | 0.6640 | 0.0166 | 0.1195 | 0.6400 | 0.9600 | 0.7500 | 4.1 | 5.1 | 9.4 |
| hybrid_64 | 0.6931 | 0.5254 | 0.8623 | 0.1015 | 0.7320 | 0.0183 | 0.1293 | 0.8000 | 0.9600 | 0.7960 | 5.5 | 6.9 | 8.8 |
| sparse_32 | 0.6177 | 0.4907 | 0.7712 | 0.0931 | 0.6560 | 0.0163 | 0.1234 | 0.6600 | 0.9600 | 0.7440 | 4.0 | 8.2 | 22.4 |
| hybrid_32 | 0.6922 | 0.5280 | 0.8740 | 0.1022 | 0.7340 | 0.0184 | 0.1307 | 0.8200 | 0.9600 | 0.8000 | 5.3 | 7.0 | 8.1 |
| sparse_16 | 0.5695 | 0.4725 | 0.6733 | 0.0895 | 0.6180 | 0.0158 | 0.1214 | 0.5200 | 0.9000 | 0.7240 | 3.5 | 5.0 | 6.5 |
| hybrid_16 | 0.6729 | 0.5189 | 0.8557 | 0.1002 | 0.7220 | 0.0181 | 0.1291 | 0.7800 | 0.9600 | 0.7900 | 5.1 | 6.7 | 8.6 |
| sparse_8 | 0.5138 | 0.4223 | 0.6702 | 0.0752 | 0.5420 | 0.0138 | 0.1060 | 0.5400 | 0.9000 | 0.6300 | 2.8 | 4.1 | 5.4 |
| hybrid_8 | 0.6655 | 0.4992 | 0.8880 | 0.0931 | 0.7020 | 0.0178 | 0.1231 | 0.8400 | 0.9600 | 0.7500 | 5.3 | 9.5 | 13.7 |

| run | compared with | overlap@10 | lost from top 10 | relevant (share, 95% CI) | not relevant | unjudged | ΔnDCG@10 [95% CI] | Δrecall@100 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| sparse_128 | sparse_uncut | 0.996 | 2 | 1 (50%, 0%-100%) | 0 (0%, 0%-0%) | 1 (50%, 0%-100%) | -0.0000 [-0.0005, +0.0005] | -0.0001 [-0.0005, +0.0002] |
| hybrid_128 | hybrid_uncut | 0.998 | 1 | 0 (0%, 0%-0%) | 1 (100%, 100%-100%) | 0 (0%, 0%-0%) | -0.0001 [-0.0003, +0.0000] | -0.0001 [-0.0004, +0.0001] |
| sparse_64 | sparse_uncut | 0.938 | 31 | 13 (42%, 27%-59%) | 7 (23%, 7%-38%) | 11 (35%, 19%-52%) | +0.0093 [-0.0019, +0.0231] | -0.0001 [-0.0009, +0.0007] |
| hybrid_64 | hybrid_uncut | 0.972 | 14 | 5 (36%, 12%-67%) | 2 (14%, 0%-38%) | 7 (50%, 15%-86%) | +0.0016 [-0.0070, +0.0121] | +0.0000 [-0.0008, +0.0008] |
| sparse_32 | sparse_uncut | 0.784 | 108 | 58 (54%, 41%-66%) | 15 (14%, 8%-21%) | 35 (32%, 20%-44%) | +0.0035 [-0.0191, +0.0275] | +0.0038 [+0.0011, +0.0065] |
| hybrid_32 | hybrid_uncut | 0.896 | 52 | 30 (58%, 44%-73%) | 5 (10%, 2%-19%) | 17 (33%, 19%-47%) | +0.0006 [-0.0173, +0.0179] | +0.0014 [-0.0006, +0.0035] |
| sparse_16 | sparse_uncut | 0.564 | 218 | 131 (60%, 50%-71%) | 22 (10%, 5%-15%) | 65 (30%, 20%-40%) | -0.0448 [-0.0930, +0.0008] | +0.0018 [-0.0054, +0.0089] |
| hybrid_16 | hybrid_uncut | 0.768 | 116 | 65 (56%, 44%-68%) | 11 (9%, 5%-15%) | 40 (34%, 22%-47%) | -0.0186 [-0.0463, +0.0083] | -0.0002 [-0.0043, +0.0038] |
| sparse_8 | sparse_uncut | 0.346 | 327 | 193 (59%, 49%-69%) | 39 (12%, 7%-17%) | 95 (29%, 21%-38%) | -0.1004 [-0.1656, -0.0404] | -0.0136 [-0.0257, -0.0020] |
| hybrid_8 | hybrid_uncut | 0.676 | 162 | 94 (58%, 47%-69%) | 19 (12%, 6%-18%) | 49 (30%, 21%-40%) | -0.0260 [-0.0631, +0.0093] | -0.0062 [-0.0122, -0.0000] |

## E2: rescoring_strategy

![e2_rescoring](e2_rescoring.png)

| run | nDCG@10 | nDCG@100 | MRR@10 | MAP@100 | P@10 | R@10 | R@100 | Hit@1 | Hit@10 | Judged@10 | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact_dense | 0.7138 | 0.5191 | 0.9073 | 0.0968 | 0.7540 | 0.0188 | 0.1238 | 0.8600 | 0.9800 | 0.8060 | 35.9 | 37.9 | 40.3 |
| dense_by_segment_os1 | 0.7136 | 0.5184 | 0.8907 | 0.0966 | 0.7540 | 0.0188 | 0.1234 | 0.8400 | 0.9600 | 0.8060 | 4.2 | 6.6 | 7.5 |
| hybrid_by_segment_os1 | 0.6916 | 0.5249 | 0.8640 | 0.1013 | 0.7280 | 0.0182 | 0.1292 | 0.8000 | 0.9600 | 0.7960 | 5.5 | 7.3 | 8.5 |
| dense_by_segment_os2 | 0.7116 | 0.5177 | 0.8873 | 0.0965 | 0.7520 | 0.0187 | 0.1234 | 0.8400 | 0.9600 | 0.8040 | 4.3 | 5.7 | 6.8 |
| hybrid_by_segment_os2 | 0.6915 | 0.5249 | 0.8640 | 0.1015 | 0.7280 | 0.0182 | 0.1294 | 0.8000 | 0.9600 | 0.7940 | 5.8 | 7.0 | 7.7 |
| dense_by_segment_os4 | 0.7138 | 0.5188 | 0.9073 | 0.0967 | 0.7540 | 0.0188 | 0.1236 | 0.8600 | 0.9800 | 0.8060 | 5.5 | 9.4 | 19.8 |
| hybrid_by_segment_os4 | 0.6937 | 0.5251 | 0.8840 | 0.1015 | 0.7300 | 0.0183 | 0.1294 | 0.8200 | 0.9800 | 0.7960 | 6.5 | 7.8 | 9.5 |
| dense_by_shard_os1 | 0.7136 | 0.5158 | 0.8907 | 0.0955 | 0.7540 | 0.0188 | 0.1223 | 0.8400 | 0.9600 | 0.8060 | 4.5 | 6.1 | 8.9 |
| hybrid_by_shard_os1 | 0.6914 | 0.5239 | 0.8640 | 0.1011 | 0.7280 | 0.0182 | 0.1290 | 0.8000 | 0.9600 | 0.7960 | 5.5 | 7.0 | 9.0 |
| dense_by_shard_os2 | 0.7116 | 0.5174 | 0.8873 | 0.0963 | 0.7520 | 0.0187 | 0.1232 | 0.8400 | 0.9600 | 0.8040 | 4.7 | 8.9 | 16.3 |
| hybrid_by_shard_os2 | 0.6915 | 0.5253 | 0.8640 | 0.1015 | 0.7280 | 0.0182 | 0.1296 | 0.8000 | 0.9600 | 0.7940 | 5.9 | 7.8 | 9.3 |
| dense_by_shard_os4 | 0.7138 | 0.5179 | 0.9073 | 0.0964 | 0.7540 | 0.0188 | 0.1232 | 0.8600 | 0.9800 | 0.8060 | 5.1 | 6.6 | 8.5 |
| hybrid_by_shard_os4 | 0.6937 | 0.5252 | 0.8840 | 0.1016 | 0.7300 | 0.0183 | 0.1295 | 0.8200 | 0.9800 | 0.7960 | 6.6 | 7.9 | 9.8 |

### by_shard against by_segment

| run | compared with | overlap@10 | lost from top 10 | relevant (share, 95% CI) | not relevant | unjudged | ΔnDCG@10 [95% CI] | Δrecall@100 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dense_by_shard_os1 | dense_by_segment_os1 | 0.998 | 1 | 0 (0%, 0%-0%) | 0 (0%, 0%-0%) | 1 (100%, 100%-100%) | +0.0000 [+0.0000, +0.0000] | -0.0011 [-0.0028, +0.0005] |
| hybrid_by_shard_os1 | hybrid_by_segment_os1 | 0.998 | 1 | 0 (0%, 0%-0%) | 0 (0%, 0%-0%) | 1 (100%, 100%-100%) | -0.0002 [-0.0005, +0.0000] | -0.0002 [-0.0010, +0.0006] |
| dense_by_shard_os2 | dense_by_segment_os2 | 0.998 | 1 | 0 (0%, 0%-0%) | 0 (0%, 0%-0%) | 1 (100%, 100%-100%) | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0007, +0.0004] |
| hybrid_by_shard_os2 | hybrid_by_segment_os2 | 0.998 | 1 | 0 (0%, 0%-0%) | 0 (0%, 0%-0%) | 1 (100%, 100%-100%) | +0.0000 [+0.0000, +0.0000] | +0.0002 [-0.0001, +0.0005] |
| dense_by_shard_os4 | dense_by_segment_os4 | 0.998 | 1 | 0 (0%, 0%-0%) | 0 (0%, 0%-0%) | 1 (100%, 100%-100%) | +0.0000 [+0.0000, +0.0000] | -0.0004 [-0.0008, -0.0000] |
| hybrid_by_shard_os4 | hybrid_by_segment_os4 | 0.998 | 1 | 0 (0%, 0%-0%) | 0 (0%, 0%-0%) | 1 (100%, 100%-100%) | +0.0000 [+0.0000, +0.0000] | +0.0001 [-0.0001, +0.0004] |

### Dense against exact dense

| run | overlap@10 | lost | relevant lost | ΔnDCG@10 [95% CI] |
|---|---|---|---|---|
| dense_by_segment_os1 | 0.994 | 3 | 1 | -0.0002 [-0.0058, +0.0041] |
| dense_by_segment_os2 | 0.998 | 1 | 1 | -0.0022 [-0.0066, +0.0000] |
| dense_by_segment_os4 | 1.000 | 0 | 0 | +0.0000 [+0.0000, +0.0000] |
| dense_by_shard_os1 | 0.992 | 4 | 1 | -0.0002 [-0.0058, +0.0041] |
| dense_by_shard_os2 | 0.996 | 2 | 1 | -0.0022 [-0.0066, +0.0000] |
| dense_by_shard_os4 | 0.998 | 1 | 0 | +0.0000 [+0.0000, +0.0000] |

### Cold runs (restart and page cache cleared, one pass over the queries; MB and ops are means over trials, see results/p4 for each trial)

| branch | strategy | oversampling | MB read | read ops | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| dense | by_segment | 1 | 182.7 | 31458 | 13.7 | 39.2 |
| hybrid | by_segment | 1 | 327.4 | 65048 | 20.1 | 69.5 |
| dense | by_segment | 2 | 272.3 | 46186 | 15.9 | 52.2 |
| hybrid | by_segment | 2 | 370.3 | 72264 | 21.1 | 77.7 |
| dense | by_segment | 4 | 450.4 | 78501 | 16.6 | 74.7 |
| hybrid | by_segment | 4 | 465.1 | 89276 | 22.2 | 100.0 |
| dense | by_shard | 1 | 77.8 | 15714 | 7.5 | 23.4 |
| hybrid | by_shard | 1 | 177.4 | 40024 | 13.1 | 56.8 |
| dense | by_shard | 2 | 105.9 | 19998 | 9.7 | 25.8 |
| hybrid | by_shard | 2 | 204.3 | 44106 | 16.0 | 50.0 |
| dense | by_shard | 4 | 149.4 | 26742 | 13.1 | 28.9 |
| hybrid | by_shard | 4 | 254.8 | 51776 | 19.1 | 49.1 |

### Disk reads during warm runs

| run | MB read | read ops |
|---|---|---|
| dense_by_segment_os1 | 0.00 | 0 |
| hybrid_by_segment_os1 | 0.00 | 0 |
| dense_by_segment_os2 | 0.00 | 0 |
| hybrid_by_segment_os2 | 0.00 | 0 |
| dense_by_segment_os4 | 0.02 | 5 |
| hybrid_by_segment_os4 | 0.00 | 0 |
| dense_by_shard_os1 | 0.01 | 3 |
| hybrid_by_shard_os1 | 0.00 | 0 |
| dense_by_shard_os2 | 0.04 | 10 |
| hybrid_by_shard_os2 | 0.02 | 4 |
| dense_by_shard_os4 | 0.02 | 4 |
| hybrid_by_shard_os4 | 0.08 | 19 |

## E3: diagnosis

![e3_causes](e3_causes.png)

| experiment | setting | sparse | dense | fusion | truncation |
|---|---|---|---|---|---|
| E1 | cap=128 | 0 | 0 | 0 | 0 |
| E1 | cap=64 | 4 | 0 | 1 | 0 |
| E1 | cap=32 | 25 | 0 | 5 | 0 |
| E1 | cap=16 | 60 | 0 | 2 | 3 |
| E1 | cap=8 | 88 | 0 | 2 | 4 |
| E2 | by_shard os=1 | 0 | 0 | 0 | 0 |
| E2 | by_shard os=2 | 0 | 0 | 0 | 0 |
| E2 | by_shard os=4 | 0 | 0 | 0 | 0 |

Causes are applied in order: truncation (outside both branches' candidates), then the changed branch (its rank got worse or it dropped out), then fusion. Per-document ranks and scores are in `results/p5/lost_documents.csv`.

## Limits
- 50 queries from one domain: findings are indicative, not universal.
- No token limit was added. Documents over 2048 tokens were encoded on the CPU (GPU memory); some exceed the dense model's stated 8192-token context.
- Qdrant says sparse cutting gives little speedup below 1 million vectors; latency is a side note.
- p99 comes from 50 queries x 5 repeats and is noisy.
- Relevant means judgement 1 or higher; unjudged documents count as not relevant in nDCG and recall.
- Docker Desktop on macOS: cold latency is weak evidence, disk reads count guest block reads, and background activity of other collections on the same server is included.
- The page cache is cleared once per cold run, so later queries can reuse pages read by earlier ones.
